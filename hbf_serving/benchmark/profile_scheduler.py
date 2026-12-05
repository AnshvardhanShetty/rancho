"""Observe measured scheduler calls. Active pages are distinct native pages
referenced by running requests, sampled every 16 calls after scheduling.
Idle wall time is outside these step-weighted distributions.
"""

from collections import Counter
from time import perf_counter_ns
from direct_backend import DirectScheduler
from direct_backend_hbf import HBFScheduler


class PressureProfile:
    recording = False

    def begin_pressure(self):
        self.steps = 0
        self.scheduler_ns = 0
        self.destination_ns = 0
        self.samples = []
        available = self.tiers.available_hbf

        def measured_available():
            start = perf_counter_ns()
            result = available()
            self.destination_ns += perf_counter_ns() - start
            return result

        self.tiers.available_hbf = measured_available
        self.recording = True

    def schedule(self, *args, **kwargs):
        if not self.recording:
            return super().schedule(*args, **kwargs)
        start = perf_counter_ns()
        output = super().schedule(*args, **kwargs)
        self.scheduler_ns += perf_counter_ns() - start
        if self.steps % 16 == 0:
            tables = self.tiers.managers[0].req_to_blocks
            pages = {
                block.block_id
                for req in self.running
                for block in tables.get(req.request_id, ())
            }
            self.samples.append(
                dict(
                    running=len(self.running),
                    waiting=len(self.waiting),
                    active_hbm=sum(self.tiers.is_hbm(p) for p in pages),
                    active_hbf=sum(self.tiers.is_hbf(p) for p in pages),
                    free_hbm=self.tiers.hbm_free_count(),
                )
            )
        self.steps += 1
        return output

    def pressure_report(self):
        return dict(
            steps=self.steps,
            scheduler_ns=self.scheduler_ns,
            available_destinations_ns=self.destination_ns,
            sample_period_steps=16,
            samples=self.samples,
        )


class MeasuredHBM(PressureProfile, DirectScheduler):
    pass


class MeasuredHBF(PressureProfile, HBFScheduler):
    pass
