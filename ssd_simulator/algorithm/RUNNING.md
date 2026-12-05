# SSD replay setup

Install the repo's Python requirements. The C++ tools also need a C++17 compiler, OpenSSL headers and `pkg-config`.

## Synthetic tests

From the repository root, run

```bash
make -C ssd_simulator recorded-support
python -m unittest discover -s ssd_simulator/algorithm/tests
```

The tests use synthetic examples to check training labels, hourly fitting and recomputation accounting.

## Prepared inputs

The runner needs a manifest that points to a prepared trace and its training records. Use a new output directory. Capacity and write allowance are measured in blocks.

```bash
python -m ssd_simulator.algorithm.run \
  --manifest /path/to/prepared-inputs.json --output /path/to/new/output \
  --ssd-blocks BLOCK_COUNT --budget-blocks WRITE_ALLOWANCE
```

The current default (`--policy all-history`) uses eight features, Poisson loss and all earlier offers for demand and ranking. For the 24× cell, use 1,953,125 SSD blocks and a four-day budget of 7,812,500 writes. The earlier comparison is available with `--policy legacy`.

The legacy run uses 81,380 GPU cache blocks. It fits each hour, replays days 4–7 with seed 17, and asks Python to refresh saved offer scores when the model changes. Each hourly folder contains the model and a `model_fit_summary.json` with its checksum. The runner then checks the write log and counts which reads SSD saved.

The manifest contains these fields.

| Key | What it supplies |
| --- | --- |
| `files` | `timestamps`, `evictions`, `features` and `sample_indices` |
| `eviction_count` and `ntrain` | Total evictions and the number before the measured replay |
| `feature_schema` | Feature names and which values are categories |
| `cumulative_labels` | Little-endian unsigned 32-bit counts with 169 rows and one column per sampled eviction. Row h counts gains observed before hour h |
| `replay` | `block_ids`, `block_counts`, `arrival_times`, `tokens`, `measured_evictions`, `reference_rows`, `block_id_count` and a `credit` group with `offsets`, `bits` and `ranks` |
| `expected_scores_sha256` and `expected_result` | Optional saved checksum and counts for an exact comparison |

Each file record has a `path` and `sha256`. Paths can be relative to the manifest. The block counts and IDs are signed 32-bit integers. The arrival times are signed 64-bit integers in microseconds. The IDs keep their request order and duplicates. The three credit files are `offsets.i64`, `credit.bits` and `credit.rank` in one directory. The original prediction checksum is in [SOURCE_VERIFICATION.json](SOURCE_VERIFICATION.json).

## Training labels

1. Use [session_accounting.cpp](support/session_accounting.cpp) to build and check the same-session read index for the prepared request sequence. Keep the request order, session IDs, block order and duplicates from the trace.
2. Run the reference policy with cold caches over days 1–3 and again over days 4–7. Check the writes and the request rows.
3. [label_replay.cpp](support/label_replay.cpp) takes the reference writes and measures what saving each sampled eviction would have added. Use `--label-samples`, `--label-credit` and `--label-event-offset`. Use offset zero for training and the earlier eviction count for measurement.
4. [reuse_labels.py](reuse_labels.py) combines the two gain files into one label row per cutoff. A read at the cutoff belongs to the following fit.

The public repo includes the code and generated examples. The full trace and prepared production inputs are private.
