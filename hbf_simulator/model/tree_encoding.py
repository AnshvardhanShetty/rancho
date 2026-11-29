# Prepare the four request features for LightGBM. Give each user seen during
# training a numeric code and use the same code when predicting. Unseen users
# get -1. Missing values, like the previous-request gap on a first turn,
# are marked as missing.

import numpy as np


def users_seen_in_training(user_ids):
    """Return sorted user IDs so their positions serve as category codes."""
    return np.unique(user_ids[np.isfinite(user_ids) & (user_ids >= 0)])


def encode_tree_features(features, user_column, known_users):
    """Keep numeric inputs and use the fitted model's codes for user IDs."""
    encoded_features = np.where(np.isfinite(features) & (features >= 0), features, np.nan)
    encoded_features[:, user_column] = -1
    if len(known_users):
        user_ids = features[:, user_column]
        user_codes = np.searchsorted(known_users, user_ids)
        valid_rows = np.flatnonzero(user_codes < len(known_users))
        known_rows = valid_rows[known_users[user_codes[valid_rows]] == user_ids[valid_rows]]
        encoded_features[known_rows, user_column] = user_codes[known_rows]
    return encoded_features
