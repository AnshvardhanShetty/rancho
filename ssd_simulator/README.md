# SSD cache simulator

When a block leaves GPU memory, RANCHO predicts how much repeated prompt work saving it could avoid. The controller ranks those predictions and spends its remaining writes on the most valuable blocks.

1. [Train](algorithm/fixed_count_training.py) the eight-feature reuse predictor. Choose the number of trees before day four, then refit hourly.
2. [Replay evictions](algorithm/all_history_replay.cpp). The [controller](algorithm/all_history_cutoff.hpp) uses all earlier offers to estimate demand and set a score cutoff every 1,000 offers.
3. [Count saved reads](algorithm/recomputation_counts.py) after the GPU cache has served the beginning of each prompt.

On the recorded workload, RANCHO saved 112,473,020 of 140,204,653 eligible block recomputations (80.22%) with 48 GB of HBM, a 1.152 TB SSD and one drive write per day, seed 17.

[Try a trained model](../models/README.md) · [Run the simulator](algorithm/RUNNING.md)
