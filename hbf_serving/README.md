# HBF serving in vLLM

GPU memory holds both active requests and cached prefixes that a later turn might reuse. RANCHO scores the newly computed KV after prefill and copies selected pages to an emulated flash tier. Once a copy finishes and active requests release the HBM page, the engine can reuse its slot.

## Results at 26 requests/s

One A100-SXM4-80GB served Qwen2.5-14B-Instruct in FP16. Each policy ran the same synthetic conversations once, with 2,000 warm-up requests followed by 1,000 measured requests of 64 output tokens each. The synthetic mix was selected to exercise cache pressure. It is a single-workload comparison.

| Policy | Cache hit rate | Output tokens/s | p95 time to first token (s) |
| --- | ---: | ---: | ---: |
| HBM only | 47.54% | 223.7 | 222.2 |
| RANCHO | **93.22%** | **281.5** | **160.5** |
| Calibrated Random | 86.54% | 275.3 | 168.8 |
| Access count | 85.27% | 274.3 | 169.2 |
| FCFA | 89.14% | 267.8 | 172.8 |
| Fixed Random | 79.67% | 261.4 | 180.7 |

Hit rate counts eligible pages served by either tier on the initial prefix lookup. Throughput counts generated tokens through the last completed reply. Time to first token starts when the request reaches intake, including time waiting for an earlier turn in the same conversation. The offered rate can exceed the rate the engine sustains. [All verified HBF measurements](benchmark/results.csv).

## Run the benchmark

Use Linux, an 80 GB A100, a C++17 compiler and a CUDA environment with vLLM 0.27.1. The recorded environment used PyTorch 2.13.0. Run these commands from the repository root with the Qwen model available to Hugging Face:

```bash
pip install -r hbf_serving/requirements.txt
make serving-controller
python hbf_serving/benchmark/run.py hbm runs/hbm --rate 26
python hbf_serving/benchmark/run.py rancho runs/rancho --rate 26
```

Each command starts a fresh engine and writes its measurements to a new output directory. The other policy names are `calibrated`, `access`, `fcfa` and `fixed`.

## Follow one request

1. [Receive it](benchmark/fixed_intake.py). Requests arrive at a fixed rate. A later turn waits until its previous turn finishes.
2. [Look up its prefix](benchmark/direct_backend.py). vLLM reuses cached KV and computes the remaining prompt. Both setups have 960 HBM pages for active requests. With flash, at most 144 idle prefix pages stay in HBM. [Idle-prefix limit](benchmark/idle_limit.py).
3. [Decide what to save](benchmark/rancho_admission.py). For each request, `RanchoAdmission.predict_reuse()` uses the same hour-72 model. Then `hbf_prefill_complete()` asks the controller whether the score justifies a write. The global cutoff and remaining write allowance determine admission. The warm-up can use one device-day of credit. Measured writes also need credit earned in elapsed time at one drive write per day.
4. [Complete the write](benchmark/direct_backend_hbf.py). A separate region of device memory emulates 13,056 HBF pages. A background worker copies KV at native GPU speed and the scheduler publishes the pages after completion. Timing is specific to this emulation.

[Benchmark entry point](benchmark/run.py) · [Earlier eight-chat demo](DEMO.md) · [Trained predictors](../models/README.md)
