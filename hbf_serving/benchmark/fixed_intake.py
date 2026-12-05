"""Independent request source and serving intake, with a per-session dependency queue.
The payload contains the actual frozen prompt. Receiver timestamps and verifies it
before the vLLM backend can admit it. All three processes use the same host clock.
"""

from collections import defaultdict, deque
import heapq
import json
import math
import multiprocessing as mp
from pathlib import Path
import time


def send_payloads(link, payloads, rate, start_pipe):
    begin = start_pipe.recv()
    for i, payload in enumerate(payloads):
        target = begin + i * 10**9 // rate
        while (left := target - time.monotonic_ns()) > 0:
            time.sleep(left / 1e9)
        link.send_bytes(payload)
    link.close()


def receive_payloads(link, report, payloads, warm, log):
    with Path(log).open("x", buffering=1) as stream:
        for i, expected in enumerate(payloads, warm):
            packet = link.recv_bytes()
            received = time.monotonic_ns()
            if packet != expected:
                raise ValueError(f"Unexpected request payload at row {i}")
            stream.write(f"{i} {received}\n")
            report.send((i, received))
    report.close()


class FixedIntake:
    def __init__(self, rows, warm, rate, dest):
        self.rows = rows
        self.warm = warm
        self.rate = rate
        self.received = {}
        self.waiting = defaultdict(deque)
        self.running = {}
        self.finished = {}
        self.ready = []
        ctx = mp.get_context("spawn")
        wire_in, wire_out = ctx.Pipe(False)
        self.events, report = ctx.Pipe(False)
        start, self.start = ctx.Pipe(False)
        payloads = [
            json.dumps(
                [i, r["session"], r["prompt_token_ids"], r["output_tokens"]],
                separators=(",", ":"),
            ).encode()
            for i, r in enumerate(rows[warm:], warm)
        ]
        self.receiver = ctx.Process(
            target=receive_payloads,
            args=(wire_in, report, payloads, warm, dest / "intake.log"),
        )
        self.sender = ctx.Process(
            target=send_payloads, args=(wire_out, payloads, rate, start)
        )
        self.receiver.start()
        self.sender.start()
        for conn in (wire_in, wire_out, report, start):
            conn.close()

    def begin_clock(self):
        # Startup is complete before the first offered slot.
        self.begin = time.monotonic_ns() + 200_000_000
        self.start.send(self.begin)
        self.start.close()
        return self.begin

    def release(self, session):
        queue = self.waiting[session]
        if queue and session not in self.running:
            idx = queue.popleft()
            self.running[session] = idx
            heapq.heappush(
                self.ready,
                (max(self.received[idx], self.finished.get(session, 0)), idx),
            )

    def completed(self, idx, finish):
        session = self.rows[idx]["session"]
        if self.running.pop(session) != idx:
            raise RuntimeError("Completed turn differs from the running turn")
        self.finished[session] = finish
        self.release(session)

    def run(self, submit, step, busy):
        total = len(self.rows) - self.warm
        try:
            while len(self.received) < total or self.ready or self.running or busy():
                while len(self.received) < total and self.events.poll():
                    idx, stamp = self.events.recv()
                    assert idx == self.warm + len(self.received)
                    self.received[idx] = stamp
                    sess = self.rows[idx]["session"]
                    self.waiting[sess].append(idx)
                    self.release(sess)
                while self.ready:
                    at, i = heapq.heappop(self.ready)
                    submit(i, at)
                if busy():
                    step()
                elif len(self.received) < total:
                    self.events.poll(0.05)
                elif self.running:
                    raise RuntimeError("Session pending without native engine work")
            for process in (self.sender, self.receiver):
                process.join(15)
                if process.exitcode != 0:
                    raise RuntimeError(f"Intake process exit {process.exitcode}")
        finally:
            for process in (self.sender, self.receiver):
                if process.is_alive():
                    process.terminate()
                    process.join()
            self.events.close()


def validate_intake(rows, rate, begin):
    n = len(rows)
    assert n >= 2
    times = [r["intake_ns"] for r in rows]
    assert times == sorted(times)
    for j, r in enumerate(rows):
        assert r["nominal"] == begin + j * 10**9 // rate
        assert (
            r["nominal"]
            <= r["intake_ns"]
            <= r["scheduled"]
            <= r["sent"]
            <= r["first"]
            <= r["finish"]
        )
    span = (times[-1] - times[0]) / 1e9
    actual = (n - 1) / span
    lags = sorted((t - r["nominal"]) / 1e9 for t, r in zip(times, rows))
    p99 = lags[math.ceil(0.99 * n) - 1]
    if abs(actual / rate - 1) > 0.02 or p99 > max(0.010, 0.5 / rate):
        raise ValueError(
            f"Intake pacing failed: requested {rate}, observed {actual}, p99 lag {p99}s"
        )
    return dict(
        intake_requests_per_second=actual,
        intake_p99_lag_s=p99,
        p95_intake_ttft_seconds=sorted(
            (r["first"] - r["intake_ns"]) / 1e9 for r in rows
        )[math.ceil(0.95 * n) - 1],
        outstanding_at_last_arrival=sum(r["finish"] > times[-1] for r in rows),
    )
