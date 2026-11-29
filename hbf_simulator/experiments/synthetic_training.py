"""Build reuse labels and train RANCHO on earlier synthetic requests.

An initial hourly predictor supplies scores for a replay that records offered
suffixes. The final model learns from later accesses to those suffixes.
Fitting and label cutoffs use model_training.py."""

import numpy as np

from hbf_simulator.model import model_training


# Keep the synthetic demo's tree limit fixed across fits.
SYNTHETIC_TREE_COUNT = 300


class SyntheticTrainingData(model_training.RequestData):
    """Supply synthetic arrays to the research training and label-selection code."""

    def __init__(self, request_blocks, arrival_times_us, sessions, features, names, offered=None):
        self.arrival_times_us = np.asarray(arrival_times_us, dtype=np.int64)
        self.request_count = len(arrival_times_us)
        self.features = list(features.T)
        self.user_column = names.index("user")
        self.offered_blocks = np.zeros(self.request_count, dtype=np.int32)
        self.hourly_reads = np.zeros((168, self.request_count), dtype=np.uint64)
        self.first_hour_not_counted = 0
        self.total_reads_for_each_request = np.zeros(self.request_count, dtype=np.int64)
        if (
            len(request_blocks) != self.request_count
            or len(sessions) != self.request_count
            or len(features) != self.request_count
        ):
            raise ValueError("Training arrays describe different request counts")
        if np.any(self.arrival_times_us < 0) or np.any(
            self.arrival_times_us[1:] < self.arrival_times_us[:-1]
        ):
            raise ValueError("Training requests must be chronological and nonnegative")
        last_session = {}
        earlier_offers_by_block = {}
        introducing_request = {}
        for request_index, blocks in enumerate(request_blocks):
            session = sessions[request_index]
            hour = int(self.arrival_times_us[request_index] // model_training.HOUR_US)
            if hour >= len(self.hourly_reads):
                raise ValueError("Request is beyond the supported training window")
            distinct_request_blocks = list(dict.fromkeys(blocks))
            if offered is None:
                # Same ownership rule as initial_reuse_counts.c: a change of
                # session starts a new introducing request for that block.
                for block in distinct_request_blocks:
                    if last_session.get(block) != session:
                        introducing_request[block] = request_index
                        self.offered_blocks[request_index] += 1
                    else:
                        self.hourly_reads[hour, introducing_request[block]] += 1
                    last_session[block] = session
                continue
            for block in distinct_request_blocks:
                if last_session.get(block) == session:
                    for offer_request_index in earlier_offers_by_block.get(block, []):
                        self.hourly_reads[hour, offer_request_index] += 1
                last_session[block] = session
            distinct_offered_blocks = list(dict.fromkeys(offered[request_index]))
            if not set(distinct_offered_blocks).issubset(distinct_request_blocks):
                raise ValueError("Training offer contains blocks outside its request")
            self.offered_blocks[request_index] = len(distinct_offered_blocks)
            for block in distinct_offered_blocks:
                earlier_offers_by_block.setdefault(block, []).append(request_index)


def predict_hourly_reuse_for_offer_replay(data, settings):
    """Fit using completed hours, then predict requests in the following hour."""
    predictions = np.zeros(data.request_count, dtype=float)
    arrival_hours = data.arrival_times_us // model_training.HOUR_US
    for hour in np.unique(arrival_hours):
        cutoff_us = int(hour * model_training.HOUR_US)
        earlier_requests, _ = data.training_examples(cutoff_us)
        if not len(earlier_requests):
            continue
        model, _ = model_training.fit_reuse_model(
            data, cutoff_us, settings, SYNTHETIC_TREE_COUNT
        )
        requests_this_hour = np.flatnonzero(arrival_hours == hour)
        predictions[requests_this_hour] = model_training.predict_reuse(
            model, data.features_for(requests_this_hour)
        )
    return predictions
