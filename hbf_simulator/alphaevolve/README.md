# Evolve a write rule

This example applies the loop from [AI-Propeller](https://arxiv.org/html/2606.00131v1#S4) to RANCHO. AlphaEvolve proposes a rule for what to write to flash. A local tuner tries a few settings and the HBF simulator counts cache hits under a fixed write cap. The best score goes back to AlphaEvolve.

The example generates its own requests and reuse scores. It compares two starting rules on the same requests, one with stock RANCHO's controller and one that starts by declining paid writes.

## Run locally

Build the simulator and install the Python requirements as in the main README. Install Node.js and the [WASI SDK](https://github.com/WebAssembly/wasi-sdk/releases). Point `WASI_SDK_PATH` at the SDK directory that contains `bin/clang++`.

```bash
export WASI_SDK_PATH=/path/to/wasi-sdk
make test-alphaevolve
python -m hbf_simulator.alphaevolve.evaluate --seed stock
python -m hbf_simulator.alphaevolve.evaluate --seed no-writes
```

The checks run on the CPU without a Google account. They compare the stock rule running through the policy worker against the built-in simulator rule and check that the simulator enforces the write cap. The evaluator uses the first half of the synthetic requests by default. Add `--full` to replay the full window.

## Generate new rules

Set up your own AlphaEvolve app and credentials using the [Google Cloud setup guide](https://docs.cloud.google.com/gemini/enterprise/docs/alphaevolve/developer-guide/get-started). Install Google's Python client from the [AlphaEvolve SDK repo](https://github.com/Google-Cloud-AI/alphaevolve-on-googlecloud) in your environment. Set `PROJECT_ID`, `GE_APP_ID`, and `LOCATION` to the values for your app.

```bash
python -m hbf_simulator.alphaevolve.run_search \
  --run-name synthetic-search --arm both --model YOUR_GEMINI_MODEL \
  --candidates 2 --tuning-trials 2 --max-minutes 30
```

This starts a paid Google Cloud search. The simulator and tuning run locally. Google receives the prompt, starting rule, hit difference from stock and the best tested settings. Each rule sees only the current offer and budget numbers. Its C++ runs in a separate WebAssembly worker, and the simulator checks and charges all writes.

The search writes the C++ proposals, the tested settings, and the scores to `build/alphaevolve/synthetic-search`. Find the desired saved rule under its arm and pass that C++ file to the local evaluator with `--policy`. Use a new run name for a fresh search.

## Read the code

- [stock_policy.cpp](stock_policy.cpp) and [no_writes_policy.cpp](no_writes_policy.cpp) are the starting rules.
- [policy_api.hpp](policy_api.hpp) lists what the simulator gives the rule and what it returns.
- [evaluate.py](evaluate.py) makes the requests and runs the policy through the HBF simulator.
- [tune_policy.py](tune_policy.py) tests the defaults and samples marked numeric settings.
- [run_search.py](run_search.py) sends the starting rule to Google, downloads proposals, and returns feedback.
