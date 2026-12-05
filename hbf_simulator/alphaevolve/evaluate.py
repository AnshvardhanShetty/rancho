"""Run flash admission rules on the same synthetic requests.

Each rule receives the same predictions and write allowance. The simulator
applies the decisions and counts cache hits and writes.
"""

import argparse
from array import array
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from ..experiments.run_simulation import load_json_file as read_json
from ..experiments.run_simulation import run_cache_simulation, run_program
from ..experiments.trace_reader import trace_array_paths

HERE = Path(__file__).resolve().parent
POLICY_DIRECTORY = HERE / "policies"
STOCK, NO_WRITES = "stock", "no-writes"
SEEDS = (17, 29, 43)
START_US = 1_000_000
SEARCH_STOP_US = 31_000_000
END_US = 61_000_000
FLASH_BLOCKS, HBM_BLOCKS, BLOCK_ID_COUNT = 24, 3, 1000
WRITE_BUDGET = 2200
COUNTS = ("requests", "credited_hits", "eligible_first_distinct", "writes")
EDIT_START = "// EVOLVE-BLOCK-START"
EDIT_END = "// EVOLVE-BLOCK-END"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--compare", action="store_true", help="Compare the three saved rules")
    mode.add_argument("--seed", choices=(STOCK, NO_WRITES))
    mode.add_argument("--policy", type=Path, help="C++ file with one editable block")
    parser.add_argument("--full", action="store_true", help="Replay the full synthetic window")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temporary:
        inputs = Path(temporary)
        prepare_synthetic_requests(inputs)
        if args.check:
            check_integration(inputs)
            return
        stop_us = END_US if args.full else SEARCH_STOP_US
        if args.compare:
            print_comparison(inputs, stop_us)
            return
        source = args.policy.read_text() if args.policy else seed_source(args.seed)
        print(json.dumps(evaluate(source, inputs, stop_us), indent=2))


def print_comparison(inputs, stop_us):
    """Show both hits and write spending for each rule on the same requests."""
    policies = (
        ("Stock RANCHO", None),
        ("First generated rule", (POLICY_DIRECTORY / "first_generated.cpp").read_text()),
        ("Follow-up rule", (POLICY_DIRECTORY / "follow_up.cpp").read_text()),
    )
    print("Synthetic replay (totals across three seeds)")
    print(f"{'Policy':<24} {'Eligible hit rate':>17} {'Blocks written':>15}")
    for name, source in policies:
        counts = evaluate(source, inputs, stop_us)["totals"]
        hit_rate = counts["credited_hits"] / counts["eligible_first_distinct"]
        print(f"{name:<24} {hit_rate:>17.2%} {counts['writes']:>15,}")


def evaluate(source, inputs, stop_us=SEARCH_STOP_US, max_seconds=60):
    deadline = time.monotonic() + max_seconds
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        module = None if source is None else compile_candidate(source, directory, max_seconds)
        results = []
        for seed in SEEDS:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise CandidateError("Evaluation timed out")
            try:
                counts = replay_one_seed(
                    inputs, seed, directory / f"seed-{seed}", stop_us, remaining, module
                )
            except subprocess.TimeoutExpired as error:
                raise CandidateError("Evaluation timed out") from error
            if not (0 <= counts["writes"] <= WRITE_BUDGET
                    and 0 <= counts["credited_hits"] <= counts["eligible_first_distinct"]):
                raise CandidateError("Replay counters are inconsistent")
            results.append({"seed": seed, "counts": {name: counts[name] for name in COUNTS}})
    totals = {name: sum(row["counts"][name] for row in results) for name in COUNTS}
    return {"seeds": results, "totals": totals}


# Synthetic requests and predictions.
def prepare_synthetic_requests(folder):
    stream = folder / "requests"
    counts, sessions, arrival_times, block_ids = trace_array_paths(stream)
    request_count = 4800
    blocks_per_request = 4
    write_array(counts, "i", [blocks_per_request] * request_count)
    write_array(sessions, "i", (row // 3 for row in range(request_count)))
    write_array(arrival_times, "q", (
        START_US + (END_US - START_US) * row // request_count
        for row in range(request_count)
    ))
    write_array(block_ids, "i", (
        (row // 3 % 250) * blocks_per_request + offset
        for row in range(request_count)
        for offset in range(blocks_per_request)
    ))
    write_array(folder / "zero.u8", "B", [0] * request_count)
    write_array(folder / "eligible.u8", "B", [1] * request_count)
    write_array(folder / "predictions.f64", "d", ((row % 7 + 1) / 2 for row in range(request_count)))
    run_program(
        "hbm_only_readable_prefix", stream, BLOCK_ID_COUNT, HBM_BLOCKS,
        START_US, END_US, folder / "hbm_only_prefix.i32",
    )


def write_array(path, kind, values):
    data = array(kind, values)
    if sys.byteorder != "little":
        data.byteswap()
    path.write_bytes(data.tobytes())


# Run the simulator with the candidate attached.
def replay_one_seed(inputs, seed, output, stop_us, timeout, module=None):
    arguments = (
        inputs / "requests", BLOCK_ID_COUNT, FLASH_BLOCKS, HBM_BLOCKS,
        inputs / "zero.u8", inputs / "eligible.u8", inputs / "predictions.f64", seed,
        WRITE_BUDGET, START_US, END_US, inputs / "hbm_only_prefix.i32", output,
    )
    # Search stops halfway through the replay. Budget pacing still uses the full window.
    environment = {"RANCHO_REPLAY_STOP_US": str(stop_us)}
    if module is None:
        return run_cache_simulation(*arguments, env=environment, timeout=timeout, use_cost_bands=True)
    node = shutil.which("node")
    if not node:
        raise RuntimeError("Install Node.js to run the policy worker")
    with subprocess.Popen(
        [node, "--max-old-space-size=64", str(HERE / "policy_worker.mjs"), str(module)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        env={"PATH": "/usr/bin:/bin"},
    ) as worker:
        send_fd, receive_fd = worker.stdin.fileno(), worker.stdout.fileno()
        environment["RANCHO_POLICY_OUTPUT_FD"] = str(send_fd)
        environment["RANCHO_POLICY_INPUT_FD"] = str(receive_fd)
        try:
            counts = run_cache_simulation(
                *arguments, env=environment, pass_fds=(send_fd, receive_fd), timeout=timeout,
                use_cost_bands=True,
            )
            worker.stdin.close()
            if worker.wait(timeout=5):
                raise CandidateError("Policy worker failed")
            return counts
        except subprocess.CalledProcessError as error:
            raise CandidateError("Simulator rejected the rule") from error
        finally:
            if worker.poll() is None:
                worker.kill()


def check_integration(inputs):
    native = evaluate(None, inputs)
    stock = evaluate(seed_source(STOCK), inputs)
    no_writes = evaluate(seed_source(NO_WRITES), inputs)
    always_write = seed_source(NO_WRITES).replace("0.0, 0.0, 0.0, 1, 0", "0.0, 0.0, 0.0, 1, 1")
    eager = evaluate(always_write, inputs)
    if stock != native or stock["totals"]["writes"] <= 0:
        raise RuntimeError("Stock policy does not match native RANCHO")
    if no_writes["totals"]["writes"] != 0 or eager["totals"]["writes"] != len(SEEDS) * WRITE_BUDGET:
        raise RuntimeError("No-writes or eager policy did not respect the write budget")
    if any(result["totals"]["eligible_first_distinct"] != native["totals"]["eligible_first_distinct"]
           for result in (no_writes, eager)):
        raise RuntimeError("Policies were scored on different reads")
    print("Stock, no paid writes and eager writes all passed the synthetic replay checks")


# Build the candidate for the policy worker.
def seed_source(arm):
    filename = arm.replace("-", "_") + "_policy.cpp"
    source = (POLICY_DIRECTORY / filename).read_text()
    if arm == STOCK:
        controller = (HERE.parent / "write_controller.hpp").read_text()
        controller_lines = (line for line in controller.splitlines() if not line.startswith("#"))
        source = "\n".join(controller_lines).strip() + "\n\n" + source
    return f"{EDIT_START}\n{source}{EDIT_END}\n"


def candidate_body(source):
    if len(source) > 80_000 or source.count(EDIT_START) != 1 or source.count(EDIT_END) != 1:
        raise CandidateError("Expected one editable block of at most 80,000 characters")
    before, _, rest = source.partition(EDIT_START)
    body, marker, after = rest.partition(EDIT_END)
    if not marker or before.strip() or after.strip():
        raise CandidateError("Put the whole rule inside the editable block")
    if re.search(r"#|%:|\?\?=|\\|\b(?:asm|__asm|__asm__)\b", body):
        raise CandidateError("Use ordinary C++ with the supplied headers")
    return body


def compile_candidate(source, directory, timeout):
    sdk = os.environ.get("WASI_SDK_PATH")
    if not sdk:
        raise RuntimeError("Set WASI_SDK_PATH to your WASI SDK directory")
    compiler = Path(sdk).expanduser().resolve() / "bin" / "clang++"
    if not compiler.is_file():
        raise RuntimeError(f"WASI SDK compiler missing at {compiler}")
    (directory / "candidate.hpp").write_text(candidate_body(source))
    module = directory / "candidate.wasm"
    command = [
        str(compiler), "-O2", "-std=c++17", "-fno-exceptions", "-fno-rtti",
        "-ffp-contract=off", "-mexec-model=reactor", "-Wl,--max-memory=67108864",
        "-Wl,--export=offer_buffer", "-Wl,--export=answer_buffer", "-Wl,--export=decide",
        "-I", str(directory), str(HERE / "policy_module.cpp"), "-o", str(module),
    ]
    try:
        build = subprocess.run(
            command, cwd=directory, env={"PATH": "/usr/bin:/bin", "TMPDIR": str(directory)},
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=min(timeout, 45),
        )
    except subprocess.TimeoutExpired as error:
        raise CandidateError("Candidate compilation timed out") from error
    if build.returncode:
        raise CandidateError("Candidate did not compile\n" + build.stderr[:4000].decode(errors="replace"))
    return module


def write_json(path, data):
    """Replace the record after writing it in full."""
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        json.dump(data, file, indent=2, allow_nan=False)
        file.write("\n")
    Path(file.name).replace(path)


class CandidateError(RuntimeError):
    """A rule or trial could not be compiled or evaluated."""


if __name__ == "__main__":
    main()
