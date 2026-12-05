# How SSD RANCHO works

RANCHO makes one decision each time a block leaves GPU memory. Keeping that block on SSD can save work if a later request needs the same prompt again.

1. **Collect examples.** For each eviction, record four facts about the request and four about the block. Count the extra prefix reads saving that block would have enabled. [Training data](training_data.py) · [Reuse labels](reuse_labels.py)
2. **Learn from earlier evictions.** Choose the number of trees using the first three days. Each hour after that, fit fresh trees with the same count, using only reads observed by then. [Model training](fixed_count_training.py)
3. **Choose writes.** Score each evicted block. Every 1,000 offers, use earlier offers to estimate future demand and find the score cutoff the remaining budget can afford. [Controller](all_history_cutoff.hpp)
4. **Count the benefit.** Replay the requests and count eligible reads that SSD serves after GPU memory has supplied what it can. [Replay](all_history_replay.cpp) · [Recomputation counts](recomputation_counts.py)

To trace one request in C++, start at `process_request()` in [all_history_replay.cpp](all_history_replay.cpp). Follow `read_cached_prefix()` for reads, then `update_hbm()` → `handle_eviction()` → `should_write()` for the SSD decision.

[Run the experiment](RUNNING.md) or [try a saved model](../../models/README.md).

The earlier comparison uses a different training recipe and gives repeatedly evicted blocks a score boost. Select it with `--policy legacy`. [Earlier model](model_training.py) · [Earlier replay](replay.cpp) · [Verification record](SOURCE_VERIFICATION.json)
