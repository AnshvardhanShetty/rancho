"""Reuse existing HBF copies and transfer their active-reader references.

Copies are identified by vLLM prefix hashes and complete 16-token pages.
An existing immutable copy requires no further write. Reference updates use
the single synchronous scheduler."""


# Find an HBF page with the same immutable prefix hash as this HBM page.
def existing_hbf(tiers, source_id):
    source = tiers.pool.blocks[source_id]
    if source.block_hash is None:
        return None
    entry = tiers.pool.cached_block_hash_to_block._cache.get(source.block_hash)
    values = (
        list(entry.values())
        if isinstance(entry, dict)
        else ([] if entry is None else [entry])
    )
    for block in values:
        if tiers.is_hbf(block.block_id):
            return block.block_id
    return None


# Move active references to an existing matching HBF copy without writing it again.
def commit_existing(tiers, pairs, *, gpu_completed):
    if gpu_completed is not True:
        raise ValueError("Prefill GPU work must complete before remapping")
    pairs = list(pairs)
    if len(set(src for src, dst in pairs)) != len(pairs):
        raise ValueError("Duplicate reuse source")
    pool = tiers.pool
    tables = tiers.managers[0].req_to_blocks
    references = {}
    for src, dst in pairs:
        if not tiers.is_hbm(src) or not tiers.is_hbf(dst):
            raise ValueError("Wrong reuse tier")
        old, new = pool.blocks[src], pool.blocks[dst]
        refs = [
            (rid, i)
            for rid, blocks in tables.items()
            for i, b in enumerate(blocks)
            if b is old
        ]
        if (
            old.block_hash is None
            or old.block_hash != new.block_hash
            or not refs
            or old.ref_cnt != len(refs)
        ):
            raise ValueError("Existing-copy identity or source references changed")
        references[src] = refs
    for src, dst in pairs:
        old, new = pool.blocks[src], pool.blocks[dst]
        if new.ref_cnt == 0:
            pool.free_block_queue.remove(new)
        pool._maybe_evict_cached_block(old)
        refs = references[src]
        for rid, i in refs:
            tables[rid][i] = new
            tiers.dirty_requests.add(rid)
        new.ref_cnt += len(refs)
        # The old page no longer has active readers after their references move.
        old.ref_cnt = 0
        # Make the old HBM page available for new computation.
        pool.free_block_queue.prepend_n([old])
    return dict(
        reused_HBF_pages=len(pairs), freed_HBM_pages=len(pairs), additional_writes=0
    )
