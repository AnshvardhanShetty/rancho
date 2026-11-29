"""Build hourly training examples, fit a reuse model, and score the next hour.

Features and saved reuse counts are in arrival order. Each fit uses reads
observed before its cutoff and the fixed tree count supplied by the experiment.
"""

import pickle
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .tree_encoding import encode_tree_features, users_seen_in_training
from .training_files import find_training_file, read_json, write_json

HOUR_US = 3_600_000_000
HOURS_IN_TRACE = 168
RECENCY_HALF_LIFE_US = 24 * HOUR_US


# Keep the data for all requests in one replay. The same position in each array refers to the same request.
# __init__ loads arrival times, the four features, offered block counts,
# and later reads broken down by hour.
# training_examples() adds reads observed before the fit, then divides each
# earlier request’s total reads by the number of blocks it offered.
# features_for() gets the four input values for the requested rows.

class RequestData:
    """Keep the features, arrival times, and reuse counts for one seed."""

    def __init__(self, arrival_times_path, features_path, feature_names, label_directory):
        # The arrival times file has one timestamp per request.
        self.arrival_times_us = np.fromfile(arrival_times_path, "<i8")
        self.request_count = len(self.arrival_times_us)
        self.user_column = feature_names.index("user")

        # The features file has one array per model input, in arrival order.
        with np.load(features_path) as feature_file:
            self.features = [feature_file[name] for name in feature_names]

        # This seed's label folder holds the report that checked the saved reuse counts.
        audit_path = find_training_file(
            label_directory, "offer_label_audit.json", "AUDIT.json"
        )
        if read_json(audit_path)["status"] != "PASS_FULL_INDEPENDENT_SUFFIX_LABEL_AUDIT":
            raise ValueError("Saved reuse counts did not pass their audit")

        # This file gives the number of blocks each request offered for writing.
        offer_sizes_path = find_training_file(
            label_directory, "offered_block_counts.i32", "c.i32"
        )
        # This file counts later reads of each request's offered blocks by hour.
        hourly_reads_path = find_training_file(
            label_directory, "hourly_reuse_counts.u64", "Y.u64"
        )
        self.offered_blocks = np.fromfile(offer_sizes_path, "<i4")
        self.hourly_reads = np.memmap(
            hourly_reads_path, "<u8", "r", shape=(HOURS_IN_TRACE, self.request_count)
        )
        if (
            any(len(column) != self.request_count for column in self.features)
            or len(self.offered_blocks) != self.request_count
            or np.any(self.offered_blocks < 0)
        ):
            raise ValueError("Feature or offer arrays do not match the request stream")

        self.first_hour_not_counted = 0
        self.total_reads_for_each_request = np.zeros(self.request_count, dtype=np.int64)

    def training_examples(self, cutoff_us):
        """Return earlier offer rows and their observed reads per offered block."""
        cutoff_hour, remainder = divmod(cutoff_us, HOUR_US)
        if remainder or not self.first_hour_not_counted <= cutoff_hour <= HOURS_IN_TRACE:
            raise ValueError(
                "Training cutoffs must advance in whole hours within the trace"
            )

        # Add the reads from hours we have not counted yet.
        reads_in_uncounted_hours = self.hourly_reads[self.first_hour_not_counted : cutoff_hour]
        reads_since_last_fit_for_each_request = reads_in_uncounted_hours.sum(axis=0, dtype=np.int64)
        self.total_reads_for_each_request += reads_since_last_fit_for_each_request
        self.first_hour_not_counted = cutoff_hour

        can_train = (self.arrival_times_us < cutoff_us) & (self.offered_blocks > 0)
        training_rows = np.flatnonzero(can_train)

        reads_per_block = (
            self.total_reads_for_each_request[training_rows] / self.offered_blocks[training_rows]
        )
        return training_rows, reads_per_block

    def features_for(self, request_rows):
        """Return one row of model inputs per selected request."""
        return np.column_stack([column[request_rows] for column in self.features]).astype(float)


# Weight the examples and fit the trees.
def training_weights(arrival_times_us, cutoff_us):
    """Give a request half as much weight for each extra day since its arrival."""
    request_age_us = cutoff_us - np.asarray(arrival_times_us, dtype=float)
    weights = np.exp2(-request_age_us / RECENCY_HALF_LIFE_US)
    return weights / weights.mean()


def fit_reuse_model(request_data, cutoff_us, model_settings, tree_count):
    """Fit fresh trees at this cutoff using the same tree count each hour."""
    training_rows, reads_per_block = request_data.training_examples(cutoff_us)
    if not len(training_rows) or not np.all(
        np.isfinite(reads_per_block) & (reads_per_block >= 0)
    ):
        raise ValueError("Expected nonnegative reuse labels for earlier offers")
    if type(tree_count) is not int or tree_count <= 0:
        raise ValueError("The fixed tree count must be a positive integer")

    weights = training_weights(request_data.arrival_times_us[training_rows], cutoff_us)
    minimum_rows = model_settings["minimum_rows_per_leaf"]
    if len(training_rows) < 2 * minimum_rows or reads_per_block.sum() == 0:
        average_reuse = float(np.average(reads_per_block, weights=weights))
        return {"average_reuse": average_reuse}, len(training_rows)

    features = request_data.features_for(training_rows)
    user_column = request_data.user_column
    known_users = users_seen_in_training(features[:, user_column])
    tree_model = lgb.LGBMRegressor(
        n_estimators=tree_count,
        objective="poisson",
        learning_rate=model_settings["learning_rate"],
        num_leaves=model_settings["max_leaves"],
        min_child_samples=minimum_rows,
        reg_alpha=0.0,
        reg_lambda=0.0,
        bagging_fraction=1.0,
        feature_fraction=1.0,
        n_jobs=1,
        verbosity=-1,
        random_state=0,
        deterministic=True,
        force_col_wise=True,
    )
    tree_model.fit(
        encode_tree_features(features, user_column, known_users),
        reads_per_block,
        sample_weight=weights,
        categorical_feature=[user_column],
    )
    model = {"trees": tree_model, "known_users": known_users, "user_column": user_column}
    return model, len(training_rows)


# Predict reuse and save the hourly model.
def predict_reuse(model, features):
    """Predict reads per offered block from each request's four inputs."""
    if "average_reuse" in model:
        return np.full(len(features), model["average_reuse"])
    if not len(features):
        return np.empty(0)

    tree_features = encode_tree_features(
        features, model["user_column"], model["known_users"]
    )
    return np.maximum(model["trees"].predict(tree_features, num_threads=1), 0.0)


def fit_and_predict_hour(
    request_data, cutoff_us, model_settings, tree_count, output_directory
):
    """Fit before an hour starts, then score the requests in that hour."""
    fit_started = time.monotonic()
    model, training_count = fit_reuse_model(
        request_data, cutoff_us, model_settings, tree_count
    )
    fit_seconds = time.monotonic() - fit_started
    first_request_index, stop_request_index = np.searchsorted(
        request_data.arrival_times_us, [cutoff_us, cutoff_us + HOUR_US]
    )
    features = request_data.features_for(slice(first_request_index, stop_request_index))
    predictions = predict_reuse(model, features)
    if not np.all(np.isfinite(predictions)):
        raise ValueError("Expected a finite reuse prediction for each request")

    # Save enough to inspect this fit later.
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=False)
    with (output_directory / "model.pkl").open("xb") as model_file:
        pickle.dump(model, model_file, protocol=5)
    predictions.astype("<f8").tofile(output_directory / "hourly_predictions.f64")
    write_json(
        output_directory / "model_fit_summary.json",
        {
            "cutoff_us": cutoff_us,
            "training_requests": training_count,
            "scheduled_tree_count": tree_count,
            "fitted_tree_count": (
                model["trees"].booster_.num_trees() if "trees" in model else 0
            ),
            "fit_seconds": fit_seconds,
            "first_prediction_row": int(first_request_index),
            "stop_prediction_row": int(stop_request_index),
        },
        exclusive=True,
    )
    return predictions, first_request_index, stop_request_index
