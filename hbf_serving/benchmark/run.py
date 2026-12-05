"""Run one HBF serving policy on the synthetic A100 workload.
Read in order: load the synthetic requests, configure the cache, start vLLM,
serve the warm-up and measured requests, then summarize hits and timings.
The second GPU-memory region emulates HBF. Run each policy in a fresh process.
"""

import argparse
import gzip
import json
import math
import os
import statistics
import time
from pathlib import Path
from features import RequestHistory
from fixed_intake import FixedIntake, validate_intake
from recording import Records, install_scheduler

HERE = Path(__file__).resolve().parent
WARMUP = 2000
MODEL = "Qwen/Qwen2.5-14B-Instruct"
REVISION = "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8"


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def load_workload():
    with gzip.open(HERE / "synthetic_requests.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    if (
        len(rows) != 3000
        or [r["output_tokens"] for r in rows] != [1] * 1900 + [64] * 1100
    ):
        raise ValueError("Unexpected warm-up or measurement schedule")
    return rows


def configure_cache(rows, arm, dest):
    """Both setups give active requests 960 HBM pages. Flash changes the idle-prefix limit."""
    with_flash = arm != "hbm"
    config = dict(
        mode="synthetic_replay",
        policy="baseline",
        arm=arm,
        updated_rancho=with_flash,
        physical_write_accounting=with_flash,
        block_tokens=16,
        native_block_bytes=3 * 1024**2,
        model_layers=48,
        idle_prefix_pages=144 if with_flash else 960,
        HBM_pages=960,
        HBF_pages=13056 if with_flash else 0,
        write_buffer_bytes=40000000,
        shared_groups=WARMUP,
        smoke=False,
        output=str(dest),
        requests={},
    )
    history = RequestHistory()
    for i, row in enumerate(rows):
        session, timestamp = row["session"], row["arrival_us"]
        features = dict(counts=row["access_counts"])
        if arm == "rancho":
            features["causal"] = history.arrival(
                i, timestamp, session, session
            ).shared()
        config["requests"][f"row{i}"] = dict(
            session=session, policy_us=timestamp, features=features
        )
    dump(dest / "plan.json", config)
    os.environ["RANCHO_DIRECT_PLAN"] = str(dest / "plan.json")
    return config


def start_engine(rows, config):
    """Configure the same model, precision, scheduler and KV geometry as the measured A100 run."""
    import torch, vllm
    from vllm import LLM
    from vllm.config import KVTransferConfig

    if (
        vllm.__version__.split("+")[0] != "0.27.1"
        or "A100" not in torch.cuda.get_device_name()
        or torch.cuda.get_device_properties(0).total_memory < 79 * 1024**3
    ):
        raise ValueError("This configuration requires vLLM 0.27.1 and an 80 GB A100")
    hbm, hbf, page = (
        config["HBM_pages"],
        config["HBF_pages"],
        config["native_block_bytes"],
    )
    scheduler = (
        "profile_scheduler.MeasuredHBF" if hbf else "profile_scheduler.MeasuredHBM"
    )
    max_prompt = max(len(r["prompt_token_ids"]) for r in rows)
    max_sequence = max(len(r["prompt_token_ids"]) + r["output_tokens"] for r in rows)
    engine = LLM(
        model=MODEL,
        revision=REVISION,
        dtype="float16",
        skip_tokenizer_init=True,
        tensor_parallel_size=1,
        enforce_eager=True,
        enable_prefix_caching=True,
        max_model_len=max(2048, max_sequence),
        max_num_seqs=16,
        max_num_batched_tokens=max(2048, max_prompt),
        block_size=16,
        num_gpu_blocks_override=1 + hbm + hbf,
        kv_cache_memory_bytes=(1 + hbm + hbf) * page,
        distributed_executor_backend="uni",
        async_scheduling=False,
        scheduler_cls=scheduler,
        attention_config={"backend": "TRITON_ATTN"},
        kv_transfer_config=KVTransferConfig(
            kv_connector="WorkloadConnector" if hbf else "DirectConnector",
            kv_connector_module_path="serving_backend" if hbf else "direct_backend",
            kv_role="kv_both",
        ),
        seed=17,
    )
    return engine


def serve(rows, engine, rate, dest):
    """Finish warm-up, then keep measuring while queued requests drain."""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    warm = WARMUP
    saved_us = [r["arrival_us"] for r in rows]
    native = engine.llm_engine
    core = native.engine_core.engine_core
    records = Records(dest)
    install_scheduler(core, records)
    params = {
        n: SamplingParams(
            temperature=0,
            max_tokens=n,
            min_tokens=n,
            ignore_eos=True,
            detokenize=False,
            output_kind=RequestOutputKind.DELTA,
        )
        for n in {r["output_tokens"] for r in rows}
    }
    states = {}
    aliases = {}
    intake = None
    last_finish = {}
    due = [0] * len(rows)

    def submit(i, at):
        """Send one prompt to vLLM and start its timing record."""
        name = f"row{i}"
        sent = time.monotonic_ns()
        alias = native.add_request(
            name,
            {"prompt_token_ids": rows[i]["prompt_token_ids"]},
            params[rows[i]["output_tokens"]],
        )
        timing = dict(
            row=i,
            session=rows[i]["session"],
            saved_arrival_us=saved_us[i],
            nominal=due[i],
            scheduled=at,
            sent=sent,
        )
        if intake is not None:
            timing["intake_ns"] = intake.received[i]
        send_log.write(json.dumps(timing) + "\n")
        states[name] = dict(
            timing, first=None, count=0, finish=None, outputs=[], output_ids=[]
        )
        aliases[alias] = name

    def step():
        """Record output tokens and release the next turn when a reply finishes."""
        for reply in native.step():
            now = time.monotonic_ns()
            record = states[aliases.get(reply.request_id, reply.request_id)]
            tokens = sum(len(x.token_ids) for x in reply.outputs)
            if tokens:
                record["outputs"].append((now, tokens))
                record["output_ids"].extend(
                    t for o in reply.outputs for t in o.token_ids
                )
            if tokens and record["first"] is None:
                record["first"] = now
            record["count"] += tokens
            if reply.finished:
                record["finish"] = now
                i = record["row"]
                assert record["count"] == rows[i]["output_tokens"], (
                    i,
                    record["count"],
                    rows[i]["output_tokens"],
                )
                records.event(
                    "requests",
                    dict(
                        **record,
                        phase="warmup" if i < warm else "measured",
                        source_row=i,
                        prompt_tokens=len(rows[i]["prompt_token_ids"]),
                        eligible_pages=sum(rows[i]["eligible_pages"]),
                    ),
                )
                last_finish[record["session"]] = now
                if intake is not None:
                    intake.completed(record["row"], now)

    with (dest / "sends.jsonl").open("x", buffering=1) as send_log:
        # Warm up one request at a time before starting the measurement clock.
        warm_begin = time.monotonic_ns()
        for i in range(warm):
            due[i] = warm_begin + (saved_us[i] - saved_us[0]) * 1000
            eligible = max(due[i], last_finish.get(rows[i]["session"], due[i]))
            delay = eligible - time.monotonic_ns()
            if delay > 0:
                time.sleep(delay / 1e9)
            submit(i, eligible)
            while states[f"row{i}"]["finish"] is None:
                step()
            while core.scheduler.has_requests():
                native.engine_core.get_output()
            if (i + 1) % 50 == 0:
                print("Warm-up complete", i + 1, "of", warm, time.time(), flush=True)
        # New turns now arrive at the offered rate, including while the engine is busy.
        core.scheduler.begin_pressure()
        intake = FixedIntake(rows, warm, rate, dest)
        begin = intake.begin_clock()
        for i in range(warm, len(rows)):
            due[i] = begin + (i - warm) * 10**9 // rate
        dump(
            dest / "MEASUREMENT_CLOCK.json",
            dict(measurement_start_ns=begin, arrival_mode="fixed-intake"),
        )
        intake.run(submit, step, native.has_unfinished_requests)
    while core.scheduler.has_requests():
        native.engine_core.get_output()
    records.close()
    measured = [states[f"row{i}"] for i in range(warm, len(rows))]
    dump(dest / "timings.json", measured)
    assert all(x["count"] == 64 and x["finish"] and x["first"] for x in measured)
    return measured, begin


def summarize(rows, measured, begin, rate, dest):
    """Count the pages served at initial lookup and include the queue in end-to-end latency."""
    warm = WARMUP
    hits = {"HBM": 0, "HBF": 0}
    seen = set()
    initial_uncached_tokens = 0
    for line in (dest / "scheduler.jsonl").read_text().splitlines():
        event = json.loads(line)
        if event["event"] != "INITIAL_PREFIX_LOOKUP":
            continue
        i = int(event["request_id"].split("-")[0][3:])
        if i < warm:
            continue
        assert i not in seen
        seen.add(i)
        initial_uncached_tokens += event["prompt_tokens"] - event["cached_tokens"]
        cached = event["cached_HBM_full_pages"] + event["cached_HBF_full_pages"]
        assert all(rows[i]["eligible_pages"][:cached]), (
            "Native hit outside scored prefix"
        )
        for k in hits:
            hits[k] += event[f"cached_{k}_full_pages"]
    assert len(seen) == len(measured)
    eligible = sum(sum(r["eligible_pages"]) for r in rows[warm:])
    hits["miss"] = eligible - sum(hits.values())
    seconds = (max(r["finish"] for r in measured) - begin) / 1e9
    tokens = sum(r["count"] for r in measured)
    # Decode speed counts the tokens generated after the first one arrives.
    decode = [
        (r["count"] - 1) * 1e9 / (r["outputs"][-1][0] - r["first"])
        for r in measured
        if r["count"] > 1 and r["outputs"][-1][0] > r["first"]
    ]

    return dict(
        eligible_pages=eligible,
        hit_pages=hits,
        cache_hit_rate=(eligible - hits["miss"]) / eligible,
        output_tokens_s=tokens / seconds,
        median_decode_tokens_s=statistics.median(decode) if decode else None,
        elapsed_s=seconds,
        uncached_prompt_tokens=initial_uncached_tokens,
        **validate_intake(measured, rate, begin),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "policy", choices=["hbm", "rancho", "calibrated", "access", "fcfa", "fixed"]
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--rate", type=int, default=26)
    args = parser.parse_args()
    if args.rate <= 0:
        parser.error("rate must be positive")
    dest = args.output.resolve()
    dest.mkdir(parents=True, exist_ok=False)
    os.environ.update(VLLM_USE_V2_MODEL_RUNNER="0", VLLM_ENABLE_V1_MULTIPROCESSING="0")
    rows = load_workload()
    config = configure_cache(rows, args.policy, dest)
    engine = start_engine(rows, config)
    measured, begin = serve(rows, engine, args.rate, dest)
    result = summarize(rows, measured, begin, args.rate, dest)
    dump(dest / "result.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
