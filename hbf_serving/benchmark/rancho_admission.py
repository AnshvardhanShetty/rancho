"""Score a completed prefill with the hour-72 HBF model, then ask the write controller.
Request features use the synthetic clock. Flash credits use elapsed wall time.
"""

import ctypes as ct
import math
from pathlib import Path
from weakref import finalize
from zipfile import ZipFile

from lightgbm import Booster
from baseline_policies import Admission

MODEL_START_US = 72 * 3_600_000_000
DAY_US = 86_400_000_000


class RanchoAdmission(Admission):
    """Use one saved predictor for the whole serving run and update the write cutoff online."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.clock = MODEL_START_US
        root = Path(__file__).resolve().parent

        with ZipFile(root.parents[1] / "models" / "hbf-hourly.zip") as archive:
            self.model = Booster(model_str=archive.read("hour-072.txt").decode())
        self.columns = [
            "user",
            "causal_request_position",
            "session_age_seconds",
            "previous_session_gap_seconds",
        ]
        self.lib = load_write_controller(root / "controller.so")
        self.wallet = self.lib.create(
            cfg["HBF_pages"], MODEL_START_US, MODEL_START_US + DAY_US
        )

        finalize(self, self.lib.release_wallet, self.wallet)

    def predict_reuse(self, features, distinct):
        """Predict reads per offered block. An empty offer has no predicted reads."""
        if not distinct:
            return 0.0
        values = [float(features[name]) for name in self.columns]
        values = [
            value if math.isfinite(value) and value >= 0 else math.nan
            for value in values
        ]
        values[0] = -1.0  # The synthetic user is unknown to the saved model.
        return max(0.0, self.model.predict([values], num_threads=1)[0])

    def hbf_prefill_complete(
        self, event, logical, features, distinct, cost, max_writable=None, **kwargs
    ):
        """Score the offer, apply the simulator's cutoff, and charge any accepted write."""
        warm, allowance = self.write_allowance()
        limit = allowance if max_writable is None else min(allowance, max_writable)
        info = self.cfg["requests"][f"row{self.row}"]
        prediction = self.predict_reuse(features["causal"], distinct)
        self.clock = max(self.clock, MODEL_START_US + info["policy_us"])
        admit = self.lib.decision(
            self.wallet,
            self.row,
            self.clock,
            17,
            distinct,
            cost,
            self.past,
            prediction,
            limit,
        )
        paid = cost if admit else 0
        self.budget.charge(paid, warm, allowance)
        assert self.lib.writes(self.wallet) == self.budget.total
        return dict(
            prediction=prediction,
            controller_limit=limit,
            admit=bool(admit),
            paid_cost=paid,
            remaining_before=allowance,
            warmup=warm,
            total_paid_writes=self.budget.total,
        )


def load_write_controller(path):
    """Tell Python how to call the four functions exported by controller.cpp."""
    library = ct.CDLL(str(path))
    integer, pointer = ct.c_int64, ct.c_void_p
    library.create.argtypes, library.create.restype = (
        [integer, integer, integer],
        pointer,
    )
    library.decision.argtypes = [
        pointer,
        integer,
        integer,
        integer,
        integer,
        integer,
        integer,
        ct.c_double,
        integer,
    ]
    library.decision.restype = ct.c_bool
    library.writes.argtypes, library.writes.restype = [pointer], integer

    library.release_wallet.argtypes = [pointer]
    library.release_wallet.restype = None
    return library
