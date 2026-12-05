"""Score a completed prefill with the hour-72 HBF model, then ask the write controller.
Request features use the synthetic clock. Flash credits use elapsed wall time.
"""

import ctypes as ct
import json
import math
import time
from pathlib import Path
from weakref import finalize
from zipfile import ZipFile

from lightgbm import Booster
from baseline_policies import Admission

DAY = 86_400_000_000
CUT = 3 * DAY


class HourlyAdmission(Admission):
    def __init__(self, cfg):
        super().__init__(cfg)
        self.clock = CUT
        root = Path(__file__).resolve().parent

        with ZipFile(root.parents[1] / "models" / "hbf-hourly.zip") as archive:
            self.model = Booster(model_str=archive.read("hour-072.txt").decode())
        self.columns = [
            "user",
            "causal_request_position",
            "session_age_seconds",
            "previous_session_gap_seconds",
        ]
        self.lib = ct.CDLL(str(root / "controller.so"))
        i, p = ct.c_int64, ct.c_void_p
        self.lib.create.argtypes, self.lib.create.restype = [i, i, i], p
        self.lib.decision.argtypes = [p, i, i, i, i, i, i, ct.c_double, i]
        self.lib.decision.restype = ct.c_bool
        self.lib.writes.argtypes, self.lib.writes.restype = [p], i

        self.lib.release_wallet.argtypes = [p]
        self.lib.release_wallet.restype = None
        self.wallet = self.lib.create(cfg["HBF_pages"], CUT, CUT + DAY)

        finalize(self, self.lib.release_wallet, self.wallet)

    def decide(self, distinct, cost, past, limit, features, logical):
        vector = [float(features[k]) for k in self.columns]
        vector = [v if math.isfinite(v) and v >= 0 else math.nan for v in vector]
        vector[0] = -1.0  # All synthetic users are unseen by the checkpoint.
        prediction = (
            max(0.0, self.model.predict([vector], num_threads=1)[0])
            if distinct
            else 0.0
        )
        self.last_prediction = prediction
        self.clock = max(self.clock, CUT + logical)
        return self.lib.decision(
            self.wallet,
            self.row,
            self.clock,
            17,
            distinct,
            cost,
            past,
            prediction,
            limit,
        )

    def hbf_prefill_complete(
        self, event, logical, features, distinct, cost, max_writable=None, **kwargs
    ):
        warm = self.row < self.cfg["shared_groups"]
        if not warm and self.begin is None:
            self.begin = json.loads(
                (Path(self.cfg["output"]) / "MEASUREMENT_CLOCK.json").read_text()
            )["measurement_start_ns"]
        allowance = self.budget.limit(time.monotonic_ns(), warm, self.begin)
        limit = allowance if max_writable is None else min(allowance, max_writable)
        info = self.cfg["requests"][f"row{self.row}"]
        admit = self.decide(
            distinct, cost, self.past, limit, features["causal"], info["policy_us"]
        )
        paid = cost if admit else 0
        self.budget.charge(paid, warm, allowance)
        assert self.lib.writes(self.wallet) == self.budget.total
        return dict(
            prediction=self.last_prediction,
            controller_limit=limit,
            admit=bool(admit),
            paid_cost=paid,
            remaining_before=allowance,
            warmup=warm,
            total_paid_writes=self.budget.total,
        )
