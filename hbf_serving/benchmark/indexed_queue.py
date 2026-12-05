"""Maintain request order and membership for the synchronous scheduler."""

from collections import OrderedDict
from itertools import islice


class IndexedQueue:
    # Keep the native free queue and build separate ordered indexes for its two tiers.
    def __init__(self, native, hbm_pages):
        self.native = native
        self.hbm_pages = hbm_pages
        # Map free HBM page IDs to their block objects while retaining replacement order.
        self.hbm = OrderedDict()
        # Keep an independent ordered index for free HBF destinations.
        self.hbf = OrderedDict()
        for block in native.get_all_free_blocks():
            self._index(block)[block.block_id] = block

    # Forward an attribute not defined by this wrapper to the object it wraps.
    def __getattr__(self, name):
        return getattr(self.native, name)

    # Select the HBM or HBF index from the page ID; reject the reserved null page.
    def _index(self, block):
        if block.block_id <= 0:
            raise ValueError("Null/sentinel page cannot enter the free tier index")
        return self.hbm if block.block_id <= self.hbm_pages else self.hbf

    # Reject pages already indexed as free, including duplicates in this batch.
    def _check_new(self, blocks):
        ids = [b.block_id for b in blocks]
        if len(ids) != len(set(ids)) or any(
            b.block_id in self._index(b) for b in blocks
        ):
            raise ValueError("Duplicate free-page insertion")

    # Remove and return the first native free page, and remove its tier index entry.
    def popleft(self):
        block = self.native.popleft()
        del self._index(block)[block.block_id]
        return block

    # Remove several native free pages and their tier index entries.
    def popleft_n(self, n):
        blocks = self.native.popleft_n(n)
        for block in blocks:
            del self._index(block)[block.block_id]
        return blocks

    # Remove the given free page from both the native queue and its tier index.
    def remove(self, block):
        index = self._index(block)
        if index.get(block.block_id) is not block:
            raise ValueError("Removal of an unindexed free page")
        self.native.remove(block)
        del index[block.block_id]

    # Add one free page at the back of the native queue and its tier index.
    def append(self, block):
        self._check_new([block])
        self.native.append(block)
        self._index(block)[block.block_id] = block

    # Add several free pages at the back of the queue and update the tier indexes.
    def append_n(self, blocks):
        blocks = list(blocks)
        self._check_new(blocks)
        self.native.append_n(blocks)
        for block in blocks:
            self._index(block)[block.block_id] = block

    # Add pages at the front while preserving their order in the tier index.
    def prepend_n(self, blocks):
        blocks = list(blocks)
        self._check_new(blocks)
        self.native.prepend_n(blocks)
        # Reverse traversal plus front insertion preserves the caller's original batch order.
        for block in reversed(blocks):
            index = self._index(block)
            index[block.block_id] = block
            index.move_to_end(block.block_id, last=False)

    # Return the first requested number of indexed HBM pages without removing them.
    def first_hbm(self, count):
        return list(islice(self.hbm.values(), count))

    # Compare each tier index against the native queue order and stop on a mismatch.
    def assert_consistent(self):
        native = self.native.get_all_free_blocks()
        for index, predicate in [
            (self.hbm, lambda b: b.block_id <= self.hbm_pages),
            (self.hbf, lambda b: b.block_id > self.hbm_pages),
        ]:
            expected = [b.block_id for b in native if predicate(b)]
            if list(index) != expected:
                raise ValueError("Native eviction order and tier index diverged")
        return True
