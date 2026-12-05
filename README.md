# RANCHO

I’m leading the development of RANCHO as first author, supervised by Prof. Juncheng Yang at Harvard SEAS as part of the Harvard Systems Group co-led by Prof. Minlan Yu & Prof. Juncheng Yang. RANCHO is an algorithm that reduces GPU memory use and prefill recomputation in LLM serving by storing prefix-KV cache to flash, allowing GPU memory to serve more active requests, increasing throughput and lowering time to first token (TTFT).

I carried out the system design, implementation, and experiments, including the reuse predictor, write-budget controller, cache simulator, and vLLM integration. The manuscript is in preparation, targeting OSDI '27.

The research is ongoing. This repository provides a limited public demo so those interested can explore my implementation and run selected components on synthetic workloads. The full research implementation and evaluation remain private and under development.

## How it works

When a language model processes a prompt, it computes keys and values (KV) for its tokens. A later request that starts with the same tokens can reuse those values. Keeping them in GPU memory (HBM) saves work, but leaves less room for active requests.

RANCHO uses flash to keep some of that KV. Its predictor estimates how much a write will help later requests. Its controller decides whether to make the write given the remaining daily allowance.

- **High-bandwidth flash (HBF)** stacks flash memory near the processor. After a prompt is processed, RANCHO decides which newly computed KV to keep in HBF for future requests.
- **Solid-state drive (SSD)** storage sits outside the GPU. When a block leaves GPU memory, RANCHO decides whether to save it on SSD so later requests can reuse it.

```mermaid
flowchart LR
    A[Computed KV] --> B[Predict later reuse]
    B --> C[Decide what is worth writing]
    C --> D[Save selected KV in flash]
    D --> E[Reuse it on later requests]
```

## Results

The recorded-trace simulator results use a private FreeInference trace with **1.49 million requests over seven days**. The trace is still private and hence not included in this repository.

### HBF in vLLM

On a synthetic workload under high GPU-memory pressure, RANCHO with emulated HBF served **25.9% more output tokens per second** than HBM alone. The time by which 95% of requests received their first token fell **27.8%**.

| At 26 offered requests/s | HBM only | HBM + HBF with RANCHO |
| --- | ---: | ---: |
| Cache hit rate | 47.54% | **93.22%** |
| Throughput (output tokens/s) | 223.7 | **281.5** |
| 95th-percentile time to first token (s) | 222.2 | **160.5** |

Both configurations used the same GPU KV pool for active requests. With HBF, we reduced the HBM available to idle prefixes by 85%. This was one run per policy on an A100 with Qwen2.5-14B-Instruct. The prototype uses GPU memory to emulate flash. [Serving code, other policies and measured rates](hbf_serving/README.md).

### Recorded-trace simulation

- **HBF.** With a 16:1 capacity exchange and one drive write per day, RANCHO reduced KV-cache HBM by **85%** and served **96.03%** of eligible reads, pooled across three seeds. [All six HBF settings](hbf_simulator/model/README.md#recorded-hbf-results).
- **SSD.** With 48 GB of HBM, a 1.152 TB SSD and one drive write per day, the eight-feature model and all-history controller avoided **80.22%** of eligible block recomputations left after HBM, on seed 17. [SSD simulator](ssd_simulator/README.md).

[Try the trained HBF and SSD predictors](models/README.md). Both include the first evaluation model and every subsequent hourly refit.

## CPU demo

Run the synthetic conversations from the vLLM example through the cache simulator on your laptop. The code trains RANCHO on earlier requests, then shows how much KV later requests reuse and how much it writes to flash.

Requires Python 3.11+, Make and a C++17 compiler. On macOS, install `libomp` for LightGBM.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make demo-serving
```

The demo processes 1,200 requests across eight conversations. It prints cache-hit ratios, GPU memory savings, recomputation and flash writes. In this example, RANCHO maintains a **95.12% cache-hit ratio with 85% less KV-cache HBM**.

For a three-request walkthrough, run `make demo`. [Example code](hbf_simulator/examples/README.md) · [Run the A100 benchmark](hbf_serving/README.md#run-the-benchmark).

## AI-Propeller extension

I adapted the [Magellan workflow from AI-Propeller](https://arxiv.org/html/2606.00131v1#S4) to see whether it could improve RANCHO’s flash write rule. AlphaEvolve asks Gemini to propose changes to the rule. A local script tries different settings and uses the simulator to measure cache hits under the same write limit.

On days 6–7 of a recorded workload, original RANCHO served **95.79%** of eligible reads, Gemini’s first rule **97.05%**, and its follow-up **97.53%**. All three started with the same cached blocks and flash write allowance for each replay seed. See the [experiment and its evaluation conditions](hbf_simulator/alphaevolve/README.md#recorded-workload-results), or [try Vizier on synthetic requests](hbf_simulator/alphaevolve/README.md#tune-a-saved-rule-with-vizier).

## Read the code

| Folder | What it contains |
| --- | --- |
| [hbf_simulator](hbf_simulator/README.md) | HBF cache simulation, reuse predictor and CPU examples. |
| [ssd_simulator](ssd_simulator/README.md) | SSD cache simulation, model training and recomputation counts. |
| [hbf_serving](hbf_serving/README.md) | HBF integration with vLLM. Under development. |

Run `make test-simulator` for the cache tests and `make test-demo` for the CPU example checks.
