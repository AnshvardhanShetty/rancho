# AlphaEvolve

[AI-Propeller](https://arxiv.org/html/2606.00131v1#S4) uses Magellan to improve how a compiler arranges machine code. AlphaEvolve asks a language model to edit the placement rule. A tuner tries different settings for that rule, and a benchmark measures how many CPU cycles it saves.

We use the same loop for RANCHO's flash write controller. Gemini proposes edits to the C++ rule that decides whether to write a request's remaining blocks to flash. Our local tuner tries the proposed settings and samples alternatives from ranges marked in the code. The simulator keeps the reuse predictions, cache sizes, and write limit the same. We send AlphaEvolve the best settings and the difference in cache hits versus stock RANCHO.

## What changed

- [First rule](policies/first_generated.cpp) adjusts how fast it aims to write, then uses recent offers to set a new score cutoff. It gives past reuse more direct credit and updates the cutoff more often.
- [Follow-up](policies/follow_up.cpp) starts from the first rule. It estimates how much data is offered for writing using the whole run so far, then ranks recent offers to set the cutoff.

## Try the saved rules

Install Node.js and the [WASI SDK](https://github.com/WebAssembly/wasi-sdk/releases). The SDK compiles each rule to WebAssembly so it can run in a separate worker that receives one offer at a time. Run these commands from the repo root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export WASI_SDK_PATH=/path/to/wasi-sdk
make demo-alphaevolve
```

This prints the hit rate and blocks written by stock RANCHO and the two generated rules on the same synthetic requests. The recorded workload and its replay inputs stay private. Run `make test-alphaevolve` to check that the policy interface matches stock RANCHO and keeps writes within the cap.

## Start a search

For new proposals, set up a [Google Cloud app and credentials](https://docs.cloud.google.com/gemini/enterprise/docs/alphaevolve/developer-guide/get-started), install the [AlphaEvolve Python client](https://github.com/Google-Cloud-AI/alphaevolve-on-googlecloud), and set `PROJECT_ID`, `GE_APP_ID`, and `LOCATION`.

```bash
python -m hbf_simulator.alphaevolve.run_search \
  --arm stock --run-name synthetic-search --model YOUR_GEMINI_MODEL --candidates 1
```

Use `--arm no-writes` to start with a rule that declines paid writes. To continue from a saved proposal, replace `--arm stock` with `--start-from path/to/policy.cpp` and use a new run name.

The default tries the proposed settings plus one sampled set per candidate. The tuner scores the first half of the synthetic replay with the full write budget and run duration. New proposals use paid Cloud access. Each run saves the rules, settings, and scores in `build/alphaevolve/<run-name>/`.

## Read the code

- [run_search.py](run_search.py) sends the starting rule, downloads proposals, and sends back their scores.
- [tune_policy.py](tune_policy.py) changes the marked numbers and keeps the settings that get the most hits.
- [evaluate.py](evaluate.py) builds each rule, replays the synthetic workload, and counts hits and writes.
- [policy_api.hpp](policy_api.hpp) lists what a rule receives and returns. [policy_module.cpp](policy_module.cpp) and [policy_worker.mjs](policy_worker.mjs) connect the rule to the simulator.
