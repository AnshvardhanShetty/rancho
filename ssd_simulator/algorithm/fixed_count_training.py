"""Choose the tree count before day four, then refit that many trees each hour.
Use all earlier sampled evictions, their observed gains and a 24-hour weight half-life.
"""

import hashlib
import time

import lightgbm as lgb
import numpy as np

from .experiment_settings import HOUR, SETTINGS
from .model_training import encode_tree_features, build_category_values


MODEL_SETTINGS = dict(
    SETTINGS,
    objective="poisson",
    learning_rate=0.1,
    monotone_constraints=[0] * 8,
    sample_cap=None,
    training="1h_all_recency24h",
)


def parameters():
    """Use HBF's tree settings without SSD's monotonic restrictions."""
    return dict(
        objective="poisson",
        learning_rate=0.1,
        num_leaves=31,
        min_child_samples=100,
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


def choose_tree_count(data, config):
    """Select once before day four, using the same six-hour HBF validation."""
    start = time.monotonic()
    cut, inner = 72 * HOUR, 66 * HOUR
    earlier_ids, earlier_labels, earlier_weights = data.training_examples(inner, config)
    ids, labels, weights = data.training_examples(cut, config)
    validation = data.sample_times[: len(ids)] >= inner
    assert len(earlier_ids) >= 200 and earlier_labels.sum() > 0 and validation.any()
    assert np.array_equal(ids[: len(earlier_ids)], earlier_ids)
    valid_ids = ids[validation]
    assert np.all(data.decision_times(valid_ids) >= inner)
    assert np.all(data.decision_times(valid_ids) < cut)
    assert np.all(data.decision_times(earlier_ids) < inner)
    categories = data.categorical_columns(config)
    training = data.feature_table(earlier_ids, config)
    validation_features = data.feature_table(valid_ids, config)
    vocab = build_category_values(training, categories)
    model = lgb.LGBMRegressor(n_estimators=300, **parameters())

    def progress(environment):
        if (environment.iteration + 1) % 50 == 0:
            print(
                "Initial tree-count selection:",
                environment.iteration + 1,
                "/ 300",
                flush=True,
            )

    model.fit(
        encode_tree_features(training, vocab),
        earlier_labels,
        sample_weight=earlier_weights,
        eval_set=[
            (encode_tree_features(validation_features, vocab), labels[validation])
        ],
        eval_sample_weight=[weights[validation]],
        eval_metric="poisson",
        categorical_feature=categories,
        callbacks=[progress],
    )
    curve = model.evals_result_["valid_0"]["poisson"]
    assert len(curve) and np.isfinite(curve).all()
    count = int(np.argmin(curve)) + 1
    record = dict(
        tree_count=count,
        maximum_trees=300,
        metric="poisson",
        curve=curve,
        inner_cut_us=inner,
        selection_cut_us=cut,
        training_examples=len(earlier_ids),
        validation_examples=len(valid_ids),
        latest_training_decision_us=int(data.decision_times(earlier_ids).max()),
        latest_validation_decision_us=int(data.decision_times(valid_ids).max()),
        future_test_reads_used=False,
        seconds=time.monotonic() - start,
    )
    return count, record


def fit_model(data, cut, config, tree_count):
    """Refit fresh trees at one cutoff while retaining the initial tree count."""
    start = time.monotonic()
    ids, labels, weights = data.training_examples(cut, config)
    assert len(ids) >= 200 and labels.sum() > 0
    features = data.feature_table(ids, config)
    categories = data.categorical_columns(config)
    vocab = build_category_values(features, categories)
    estimator = lgb.LGBMRegressor(n_estimators=tree_count, **parameters())
    estimator.fit(
        encode_tree_features(features, vocab),
        labels,
        sample_weight=weights,
        categorical_feature=categories,
    )
    actual = estimator.booster_.num_trees()
    assert actual == tree_count, (actual, tree_count)
    latest = int(data.sample_times[len(ids) - 1])
    assert latest < cut
    model = dict(
        kind="tree",
        mean=float(np.average(labels, weights=weights)),
        fit=estimator,
        vocab=vocab,
        target="raw",
        config=dict(config),
        data_identity_sha256=data.identity,
        cut_us=cut,
    )
    record = dict(
        cut_us=cut,
        tree_count=tree_count,
        fitted_tree_count=actual,
        train_rows=len(ids),
        max_train_decision_us=latest,
        objective="poisson",
        parameters=parameters(),
        weighting="normalized recency24h",
        sample_cap=None,
        label_source_sha256=data.manifest["cumulative_labels"]["sha256"],
        target_sha256=hashlib.sha256(labels.astype("<f8").tobytes()).hexdigest(),
        seconds=time.monotonic() - start,
    )
    return model, record
