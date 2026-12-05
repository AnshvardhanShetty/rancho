"""Record scheduler activity and timing on a shared monotonic clock."""

import atexit, json, time
from pathlib import Path
from collections import Counter


class Records:
    def __init__(self, dest):
        self.dest = Path(dest)
        self.streams = {}
        self.last_flush = time.monotonic()
        atexit.register(self.close)

    def event(self, name, record):
        if name not in self.streams:
            self.streams[name] = (self.dest / (name + ".jsonl")).open(
                "x", buffering=131072
            )
        self.streams[name].write(
            json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
        )
        now = time.monotonic()
        if now - self.last_flush >= 2:
            for stream in self.streams.values():
                stream.flush()
            self.last_flush = now

    def close(self):
        for stream in self.streams.values():
            stream.close()
        self.streams.clear()


def install_scheduler(core, records):
    scheduler = core.scheduler
    manager = scheduler.kv_cache_manager
    allocate = manager.allocate_slots
    schedule = scheduler.schedule
    tiers = getattr(scheduler, "tiers", None)

    def free():
        return (
            tiers.hbm_free_count()
            if tiers is not None
            else manager.block_pool.get_num_free_blocks()
        )

    def observe(request, *args, **kwargs):
        before = free()
        at = time.monotonic_ns()
        result = allocate(request, *args, **kwargs)
        end = time.monotonic_ns()
        if result is None or request.num_computed_tokens == 0:
            records.event(
                "allocation",
                dict(
                    request=request.request_id,
                    begin_ns=at,
                    end_ns=end,
                    free_hbm_before=before,
                    free_hbm_after=free(),
                    returned_none=result is None,
                    computed_before=request.num_computed_tokens,
                    new_tokens=kwargs.get(
                        "num_new_tokens",
                        args[0] if args and isinstance(args[0], int) else None,
                    ),
                ),
            )
        return result

    pool = manager.block_pool
    previous_evict = pool._maybe_evict_cached_block

    def evict(block):
        key = block.block_hash
        result = previous_evict(block)
        if key is not None and block.block_hash is None:
            records.event(
                "cache_eviction",
                dict(
                    t_ns=time.monotonic_ns(),
                    slot=block.block_id,
                    tier="HBF" if tiers and tiers.is_hbf(block.block_id) else "HBM",
                    key=repr(key),
                ),
            )
        return result

    pool._maybe_evict_cached_block = evict
    step = 0
    next_census = 0

    def scheduled(*a, **kw):
        nonlocal step, next_census
        start = time.monotonic_ns()
        out = schedule(*a, **kw)
        end = time.monotonic_ns()
        scheduled_tokens = out.num_scheduled_tokens
        preempted = list(getattr(out, "preempted_req_ids", None) or ())
        records.event(
            "schedule",
            dict(
                step=step,
                begin_ns=start,
                end_ns=end,
                running=len(scheduler.running),
                waiting=len(scheduler.waiting),
                free_hbm=free(),
                tokens=scheduled_tokens,
                preempted=preempted,
            ),
        )
        if end >= next_census:
            counts = Counter()
            for b in pool.blocks:
                if b.is_null:
                    continue
                tier = "hbf" if tiers and tiers.is_hbf(b.block_id) else "hbm"
                state = (
                    "referenced"
                    if b.ref_cnt
                    else "evictable_cached"
                    if b.block_hash is not None
                    else "unused"
                )
                counts[tier + "_" + state] += 1
            pending = getattr(scheduler, "pending_writes", None)
            records.event(
                "occupancy",
                dict(
                    t_ns=end,
                    running=len(scheduler.running),
                    waiting=len(scheduler.waiting),
                    pending_hbf_sources=len(pending.sources)
                    if pending is not None
                    else 0,
                    pages=counts,
                ),
            )
            next_census = end + 1_000_000_000
        step += 1
        return out

    manager.allocate_slots = observe
    scheduler.schedule = scheduled
