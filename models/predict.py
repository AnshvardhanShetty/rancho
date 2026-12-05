"""Score one new request or eviction with a saved hourly LightGBM predictor.

All example users are unseen. The model returns a reuse estimate before the
write controller decides whether the flash budget can afford a write.
"""

import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from lightgbm import Booster

FEATURES = {
    "hbf": [
        "user",
        "causal_request_position",
        "session_age_seconds",
        "previous_session_gap_seconds",
    ],
    "ssd": [
        "causal_request_position",
        "previous_session_gap_seconds",
        "prior_eviction_count",
        "prior_touch_count",
        "seconds_in_HBM",
        "seconds_since_last_touch",
        "session_age_seconds",
        "user",
    ],
}


def load_model(tier, hour):
    """Load the predictor fitted at the start of this evaluation hour."""
    if tier not in FEATURES or not 72 <= hour <= 167:
        raise ValueError("Choose hbf or ssd and an hour from 72 to 167")
    with ZipFile(Path(__file__).with_name(f"{tier}-hourly.zip")) as archive:
        return Booster(model_str=archive.read(f"hour-{hour:03}.txt").decode())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tier", choices=FEATURES)
    parser.add_argument("--hour", type=int, default=72)
    parser.add_argument(
        "--turn",
        type=int,
        required=True,
        help="Zero-based request position in the session",
    )
    parser.add_argument(
        "--age", type=float, required=True, help="Seconds since the session began"
    )
    parser.add_argument(
        "--gap",
        type=float,
        required=True,
        help="Seconds since the previous request, or -1 on the first turn",
    )
    for flag in ["prior-evictions", "prior-touches", "residence", "since-touch"]:
        parser.add_argument(
            "--" + flag,
            type=float,
            help="SSD eviction feature (counts, or seconds for the two time fields)",
        )
    args = parser.parse_args()
    row = dict(
        user=-1,
        causal_request_position=args.turn,
        session_age_seconds=args.age,
        previous_session_gap_seconds=args.gap,
        prior_eviction_count=args.prior_evictions,
        prior_touch_count=args.prior_touches,
        seconds_in_HBM=args.residence,
        seconds_since_last_touch=args.since_touch,
    )
    if any(row[name] is None for name in FEATURES[args.tier]):
        parser.error(
            "SSD needs --prior-evictions, --prior-touches, --residence and --since-touch"
        )
    features = [
        row[name] if name == "user" or row[name] >= 0 else np.nan
        for name in FEATURES[args.tier]
    ]
    score = load_model(args.tier, args.hour).predict([features], num_threads=1)[0]
    print(f"{score:.6f}")


if __name__ == "__main__":
    main()
