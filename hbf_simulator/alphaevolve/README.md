# AlphaEvolve

AlphaEvolve proposes a flash admission rule. RANCHO tests it on synthetic requests under a fixed write budget. The search starts from stock RANCHO and from a rule that declines paid writes. [AI-Propeller workflow](https://arxiv.org/html/2606.00131v1#S4)

## Run locally

Install the repo’s Python requirements, Node.js, and the [WASI SDK](https://github.com/WebAssembly/wasi-sdk/releases).

```bash
export WASI_SDK_PATH=/path/to/wasi-sdk
make test-alphaevolve
python -m hbf_simulator.alphaevolve.evaluate --seed stock
```

Use `--seed no-writes` for the other starter or `--policy rule.cpp` for a saved rule. Add `--full` to replay the entire synthetic trace.

## Run a search

Set up your [Google Cloud app and credentials](https://docs.cloud.google.com/gemini/enterprise/docs/alphaevolve/developer-guide/get-started), install the [AlphaEvolve Python client](https://github.com/Google-Cloud-AI/alphaevolve-on-googlecloud), and set `PROJECT_ID`, `GE_APP_ID`, and `LOCATION`.

```bash
python -m hbf_simulator.alphaevolve.run_search \
  --run-name synthetic-search --model YOUR_GEMINI_MODEL
```

The paid Cloud search proposes code. The local simulator scores it. Rules and scores go under `build/alphaevolve/synthetic-search`.

## Read the code

- [run_search.py](run_search.py) fetches proposals and sends their scores back.
- [evaluate.py](evaluate.py) replays one rule and counts hits and writes.
- [tune_policy.py](tune_policy.py) tries different numbers in the same rule.
