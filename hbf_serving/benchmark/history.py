"""Track earlier same-session reads beyond the HBM-only prefix."""

from collections import OrderedDict


class FilteredHistory:
    """Keep past reuse counts and an independent HBM-only comparison cache."""

    # Start with empty comparison-cache contents and reuse counts.
    def __init__(self, capacity):
        """Start with empty comparison-cache contents and reuse counts."""
        self.capacity = capacity
        self.cache = OrderedDict()
        self.stamps = {}
        self.counts = {}
        self.processed = set()

    # Read earlier reuse and stage new observations for after this decision.
    def prepare(self, request_id, keys, session, suffix_begin):
        """Read earlier reuse and stage new observations for after this decision."""
        assert request_id not in self.processed and 0 <= suffix_begin <= len(keys)
        # Count the consecutive prefix available in the separate HBM-only comparison cache.
        readable = 0
        for key in keys:
            if key not in self.cache:
                break
            # Mark this history-cache entry as most recently used.
            self.cache.move_to_end(key)
            readable += 1
        # Keep each offered suffix identity once, preserving its first appearance.
        suffix = list(dict.fromkeys(keys[suffix_begin:]))
        # Use counts from earlier decisions only, once for each distinct offered block.
        past = sum(self.counts.get(k, 0) for k in suffix)
        pending = []
        seen = set()
        for j, key in enumerate(keys):
            if key in seen:
                continue
            seen.add(key)
            # Credit only same-session reuse that the independent HBM-only prefix did not
            # serve.
            if j >= readable and self.stamps.get(key) == session:
                pending.append(key)
        # Return a staged history record; prepare() has not yet added this request's reuse
        # counts.
        return dict(
            request_id=request_id,
            keys=keys,
            session=session,
            suffix_begin=suffix_begin,
            shadow_cached_pages=readable,
            past_filtered_reuses=past,
            pending=pending,
        )

    # Apply the staged observations after the write decision.
    def commit(self, t):
        """Apply the staged observations after the write decision."""
        for key in t["keys"][t["shadow_cached_pages"] :]:
            if self.capacity:
                self.cache[key] = True
                self.cache.move_to_end(key)
                if len(self.cache) > self.capacity:
                    # Remove the least recently used entry, at the front of the ordered map.
                    self.cache.popitem(last=False)
        for key in t["pending"]:
            # Apply one new filtered reuse observation after admission has used the earlier
            # counts.
            self.counts[key] = self.counts.get(key, 0) + 1
        for key in t["keys"]:
            # Remember this block's most recent session, even when it was not admitted.
            self.stamps[key] = t["session"]
        self.processed.add(t["request_id"])
