"""Background writes for one GPU and one emulated HBF write channel.

A single worker copies chunks at the GPU's native speed. The scheduler
owns the pages across steps. Futures carry completion or failure, never KV
payloads. GPU memory emulates HBF and timing is not a hardware measurement.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
import time


class WriteChannel:
    def __init__(self, page_bytes, chunk_bytes, copy):
        if page_bytes <= 0 or chunk_bytes < page_bytes:
            raise ValueError("Invalid HBF write geometry")
        self.chunk_pages = chunk_bytes // page_bytes
        self.copy = copy
        self.executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="hbf-write"
        )
        self.pending = deque()
        self.next_id = 0

    def submit(self, pairs):
        chunks = []
        for start in range(0, len(pairs), self.chunk_pages):
            chunk = pairs[start : start + self.chunk_pages]
            ticket = self.next_id
            self.next_id += 1
            self.pending.append(self.executor.submit(self._write, ticket, chunk))
            chunks.append(dict(ticket=ticket, pairs=chunk))
        return chunks

    def _write(self, ticket, pairs):
        begin = time.monotonic_ns()
        self.copy(pairs)  # Returns only after every layer in the chunk is copied.
        return dict(
            ticket=ticket, pairs=pairs, begin_ns=begin, end_ns=time.monotonic_ns()
        )

    def poll(self):
        completed = []
        while self.pending and self.pending[0].done():
            completed.append(self.pending.popleft().result())
        return completed

    def close(self):
        self.executor.shutdown(wait=True)
        self.poll()  # Surface a failed write even during shutdown.


class PendingPages:
    """Scheduler-owned pins for immutable pages, with one destination per hash.

    The single synchronous scheduler installs pins before processing request
    completion or scheduling another lookup. Readers can come and go between
    submission and publication. Only whole completed chunks can be published.
    """

    def __init__(self, tiers):
        self.tiers = tiers
        self.by_hash = {}
        self.sources = {}  # Destination -> insertion-ordered, unique HBM source IDs.

    def reserve(self, src, dst):
        pool = self.tiers.pool
        source, target = pool.blocks[src], pool.blocks[dst]
        key = source.block_hash
        if not self.tiers.is_hbm(src) or not self.tiers.is_hbf(dst) or key is None:
            raise ValueError(
                "Pending write requires an immutable HBM source and HBF target"
            )
        if dst in self.sources:
            if self.by_hash.get(key) != dst:
                raise ValueError("Pending destination already owns different data")
        else:
            if (
                key in self.by_hash
                or target.ref_cnt
                or dst not in pool.free_block_queue.hbf
            ):
                raise ValueError("Cannot reserve HBF destination")
            pool.touch([target])
            pool._maybe_evict_cached_block(target)
            self.by_hash[key] = dst
            self.sources[dst] = {}
        if src not in self.sources[dst]:
            pool.touch([source])
            self.sources[dst][src] = None

    def publish(self, pairs):
        pool = self.tiers.pool
        tables = self.tiers.managers[0].req_to_blocks
        moves = {}
        for primary, dst in pairs:
            sources = self.sources.get(dst)
            if not sources or next(iter(sources)) != primary:
                raise ValueError("Unrecognized completed HBF write")
            target = pool.blocks[dst]
            if target.ref_cnt != 1 or target.block_hash is not None:
                raise ValueError("Pending HBF page became visible")
            for src in sources:
                old = pool.blocks[src]
                if src in moves or self.by_hash.get(old.block_hash) != dst:
                    raise ValueError("Pending HBM identity changed")
                moves[src] = (target, [])
        for rid, blocks in tables.items():
            for i, block in enumerate(blocks):
                if block.block_id in moves:
                    moves[block.block_id][1].append((rid, i))
        for src, (_, refs) in moves.items():
            if pool.blocks[src].ref_cnt != 1 + len(refs):
                raise ValueError(
                    "HBM source lost its transfer pin or has unknown readers"
                )

        for primary, dst in pairs:
            old = pool.blocks[primary]
            del self.by_hash[old.block_hash]
            pool.move_block_hashes(old, pool.blocks[dst])
            for src in self.sources.pop(dst):
                source = pool.blocks[src]
                if src != primary:
                    pool._maybe_evict_cached_block(source)
                target, refs = moves[src]
                for rid, i in refs:
                    tables[rid][i] = target
                    self.tiers.dirty_requests.add(rid)
                target.ref_cnt += len(refs)
                source.ref_cnt = 0
                pool.free_block_queue.prepend_n([source])
            # With no readers the completed copy remains in the prefix cache
            # and is now eligible for replacement in normal eviction order.
            pool.free_blocks([pool.blocks[dst]])
        return dict(migrated_pages=len(pairs), freed_HBM_pages=len(moves))
