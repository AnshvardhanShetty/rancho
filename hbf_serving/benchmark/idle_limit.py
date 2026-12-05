"""Cap only hashed idle HBM pages. Both tiers retain native queue order.
An asynchronous copy holds its source referenced until publication. Maintain an
ordered index of idle prefix hashes so HBF operations take constant time. Move
cleared HBM victims to the front in the same order as the offline warm-up model.
"""

from collections import OrderedDict


def install(pool, cap):
    queue = pool.free_block_queue
    idle = OrderedDict(
        (key, b) for key, b in queue.hbm.items() if b.block_hash is not None
    )
    append, append_n, prepend_n = queue.append, queue.append_n, queue.prepend_n
    remove, popleft, popleft_n = queue.remove, queue.popleft, queue.popleft_n

    def trim():
        recycled = []
        while len(idle) > cap:
            _, block = idle.popitem(last=False)
            if block.ref_cnt or block.is_null:
                raise ValueError("Referenced HBM page on free list")
            pool._maybe_evict_cached_block(block)
            if block.block_hash is not None:
                raise ValueError("Unable to evict idle prefix")
            remove(block)
            recycled.append(block)
        if recycled:
            prepend_n(recycled[::-1])

    def register(block, front=False):
        if block.block_id <= queue.hbm_pages and block.block_hash is not None:
            if block.ref_cnt:
                raise ValueError("Active page on free list")
            idle[block.block_id] = block
            if front:
                idle.move_to_end(block.block_id, last=False)

    def add(block):
        append(block)
        register(block)
        trim()

    def add_many(blocks):
        items = list(blocks)
        append_n(items)
        for block in items:
            register(block)
        trim()

    def add_front(blocks):
        items = list(blocks)
        prepend_n(items)
        for block in reversed(items):
            register(block, True)
        trim()

    def discard(block):
        remove(block)
        idle.pop(block.block_id, None)

    def take():
        b = popleft()
        idle.pop(b.block_id, None)
        return b

    def take_many(count):
        blocks = popleft_n(count)
        for b in blocks:
            idle.pop(b.block_id, None)
        return blocks

    queue.append, queue.append_n, queue.prepend_n = add, add_many, add_front
    queue.remove, queue.popleft, queue.popleft_n = discard, take, take_many
    trim()
