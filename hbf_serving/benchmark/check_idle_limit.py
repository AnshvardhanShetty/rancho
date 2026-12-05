"""Exercise the actual tier index against an independent idle-cache model.
Assumes only zero-reference physical blocks are on the free queue. Includes
HBM hits/reuse, active copies, HBF pages, blank blocks, and batched releases.
"""

from collections import deque
from types import SimpleNamespace as NS
import random
from indexed_queue import IndexedQueue
from idle_limit import install


class Queue(deque):
    def get_all_free_blocks(self):
        return list(self)

    def popleft_n(self, n):
        return [self.popleft() for _ in range(n)]

    def prepend_n(self, bs):
        self.extendleft(reversed(bs))

    def append_n(self, bs):
        self.extend(bs)


def run():
    r = random.Random(17)
    blocks = [
        NS(block_id=i, block_hash=i if i % 4 else None, ref_cnt=0, is_null=False)
        for i in range(1, 35)
    ]
    queue = IndexedQueue(Queue(blocks), 20)
    gold = list(range(1, 35))
    gh = {b.block_id: b.block_hash for b in blocks}
    gs = set()

    def clear(b):
        assert b.ref_cnt == 0
        b.block_hash = None

    def gold_trim():
        candidates = [i for i in gold if i <= 20 and gh[i] is not None]
        for victim in candidates[: max(0, len(candidates) - 5)]:
            gh[victim] = None
            gold.remove(victim)
            gold.insert(0, victim)

    install(NS(free_block_queue=queue, _maybe_evict_cached_block=clear), 5)
    gold_trim()
    for _ in range(1200):
        if not gs or (gold and r.random() < 0.55):
            n = r.randint(1, min(3, len(gold)))
            if n == 1:
                i = r.choice(gold)
                b = blocks[i - 1]
                queue.remove(b)
                gold.remove(i)
                taken = [b]
            else:
                taken = queue.popleft_n(n)
                assert [b.block_id for b in taken] == gold[:n]
                del gold[:n]
            for b in taken:
                gs.add(b.block_id)
                b.ref_cnt = 1
                if r.random() < 0.7:
                    b.block_hash = r.randrange(1000)
                gh[b.block_id] = b.block_hash
        else:
            ids = r.sample(sorted(gs), r.randint(1, min(4, len(gs))))
            items = [blocks[i - 1] for i in ids]
            for b in items:
                b.ref_cnt = 0
            gs.difference_update(ids)
            if r.random() < 0.5:
                queue.prepend_n(items)
                gold[:0] = ids
            elif len(items) == 1:
                queue.append(items[0])
                gold.extend(ids)
            else:
                queue.append_n(items)
                gold.extend(ids)
            gold_trim()
        assert (
            queue.assert_consistent()
            and [b.block_id for b in queue.get_all_free_blocks()] == gold
        )
        assert all(gh[b.block_id] == b.block_hash for b in blocks)
    print("1,200 mixed allocator operations verified")


if __name__ == "__main__":
    run()
