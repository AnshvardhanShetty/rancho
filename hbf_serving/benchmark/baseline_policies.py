"""Choose baseline writes using earlier accesses or a seeded draw and the same physical budget."""

import json
import time
from pathlib import Path

from physical_time import PhysicalBudget


def selected(row, numerator, denominator):
    mask = (1 << 64) - 1
    x = (row * 0x9E3779B97F4A7C15 & mask) ^ 17
    for factor in (0xFF51AFD7ED558CCD, 0xC4CEB9FE1A85EC53):
        x = ((x ^ (x >> 33)) * factor) & mask
    return (x ^ (x >> 33)) * denominator < numerator * (1 << 64)


class Admission:
    def __init__(self, cfg):
        self.cfg = cfg
        self.origin = time.monotonic_ns()
        self.budget = PhysicalBudget(cfg["HBF_pages"], self.origin)
        self.begin = None

    def set_request_context(self, rid):
        self.row = int(rid.split("-")[0].removeprefix("row"))

    def set_past(self, past):
        self.past = past

    def write_allowance(self):
        """Read the real clock to find how many pages the worker can write now."""
        warm = self.row < self.cfg["shared_groups"]
        if not warm and self.begin is None:
            self.begin = json.loads(
                (Path(self.cfg["output"]) / "MEASUREMENT_CLOCK.json").read_text()
            )["measurement_start_ns"]
        now = time.monotonic_ns()
        allowance = self.budget.limit(now, warm, self.begin)
        return warm, allowance

    def hbf_prefill_complete(self, event, logical, features, distinct, cost, **kwargs):
        warm, allowance = self.write_allowance()
        arm = self.cfg["arm"]
        if arm == "fcfa":
            admit = cost <= allowance
        elif arm == "access":
            counts = features["counts"]
            admit = cost <= allowance and counts[len(counts) - distinct] >= 3
        else:
            fraction = {"fixed": (1, 2), "calibrated": (592485, 4298734)}[arm]
            admit = cost <= allowance and (cost == 0 or selected(self.row, *fraction))
        paid = cost if admit else 0
        self.budget.charge(paid, warm, allowance)
        return dict(
            admit=bool(admit),
            paid_cost=paid,
            remaining_before=allowance,
            warmup=warm,
            total_paid_writes=self.budget.total,
        )
