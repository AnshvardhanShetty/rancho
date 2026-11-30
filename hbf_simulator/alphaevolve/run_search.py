"""Ask AlphaEvolve for a flash rule and replay each proposal locally.

Start from an existing policy, tune the numbers in each proposal, then send
back its hit-count difference versus stock RANCHO.
"""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import time

from .evaluate import (
    NO_WRITES, STOCK, CandidateError, candidate_body, check_integration, evaluate,
    prepare_synthetic_requests, read_json, seed_source, write_json,
)
from .tune_policy import tune_policy

METRIC = "extra_cache_hits"
INVALID_SCORE = -1_000_000_000_000
SOURCE_NAME = "policy.cpp"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    starting_policy = parser.add_mutually_exclusive_group()
    starting_policy.add_argument("--arm", choices=(STOCK, NO_WRITES, "both"), default="both")
    starting_policy.add_argument("--start-from", type=Path, help="Continue from a saved C++ rule")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--model", required=True, help="Gemini model available to your app")
    parser.add_argument("--candidates", type=int, default=2, help="new proposals per starting rule")
    parser.add_argument("--tuning-trials", type=int, default=2, help="trials per proposal, including defaults")
    parser.add_argument("--max-minutes", type=int, default=30, help="wall-clock limit per search")
    parser.add_argument("--evaluation-minutes", type=int, default=2, help="local limit per proposal")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9-]*", args.run_name):
        parser.error("Use letters, digits and hyphens for the run name")
    if min(args.candidates, args.tuning_trials, args.max_minutes, args.evaluation_minutes) < 1:
        parser.error("Use positive search limits")
    cloud_variables = ("PROJECT_ID", "GE_APP_ID", "LOCATION")
    missing = [name for name in cloud_variables if not os.environ.get(name)]
    if missing:
        parser.error("Set " + ", ".join(missing))
    if os.environ["LOCATION"] not in {"global", "us", "eu"}:
        parser.error("Use your AlphaEvolve app location: global, us or eu")

    if args.start_from:
        source = args.start_from.read_text()
        candidate_body(source)
        starting_rules = [("custom", source)]
    else:
        arms = (STOCK, NO_WRITES) if args.arm == "both" else (args.arm,)
        starting_rules = [(arm, seed_source(arm)) for arm in arms]

    root = Path(__file__).resolve().parents[2]
    output = root / "build" / "alphaevolve" / args.run_name
    output.mkdir(parents=True, exist_ok=True)
    with (output / "search.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory() as temporary:
            inputs = Path(temporary)
            prepare_synthetic_requests(inputs)
            check_integration(inputs)
            baseline_hits = evaluate(None, inputs)["totals"]["credited_hits"]
            settings = {
                "model": args.model,
                "max_programs": args.candidates + 1,  # Google counts the starting rule.
                "tuning_trials": args.tuning_trials,
                "max_minutes": args.max_minutes,
                "evaluation_minutes": args.evaluation_minutes,
                "cloud_target_sha256": hashlib.sha256(
                    json.dumps([os.environ[name] for name in cloud_variables]).encode()
                ).hexdigest(),
                "stock_code_sha256": hashlib.sha256(seed_source(STOCK).encode()).hexdigest(),
                "input_sha256": {
                    path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in sorted(inputs.iterdir())
                },
            }

            def replay(source, remaining_seconds):
                return evaluate(source, inputs, max_seconds=remaining_seconds)

            for arm, source in starting_rules:
                starting_hits = (
                    baseline_hits if arm == STOCK
                    else evaluate(source, inputs)["totals"]["credited_hits"]
                )
                # Match the starting code when resuming a named search.
                run_settings = {
                    **settings,
                    "seed_sha256": hashlib.sha256(source.encode()).hexdigest(),
                }
                search_from_starting_rule(
                    arm, source, output / arm, run_settings, baseline_hits, starting_hits, replay
                )


def search_from_starting_rule(
    arm, source, run_directory, settings, baseline_hits, starting_hits, replay
):
    client = make_cloud_client()
    run_directory.mkdir(parents=True, exist_ok=True)
    report_path = run_directory / "run.json"
    if report_path.exists():
        report = read_json(report_path)
    else:
        report = register_search(
            client, arm, source, run_directory, settings, baseline_hits, starting_hits
        )
    if any(report.get(key) != value for key, value in settings.items()):
        raise ValueError("Saved run settings differ. Give the new campaign a different name.")
    if report["status"] not in {"running", "starting"}:
        print(f"{arm}: saved run is {report['status']}", flush=True)
        return

    experiment = report["experiment"]
    if report["status"] == "starting":
        status = client.get_alpha_evolve_experiment(experiment)
        if not status:
            raise RuntimeError("Could not look up the saved experiment")
        if status.get("state") == "CREATED":
            if client.start_experiment(experiment) is None:
                raise RuntimeError("Google did not confirm experiment start")
        elif status.get("state") not in {"STARTED", "RUNNING"}:
            raise RuntimeError(f"Saved experiment is {status.get('state')}; cannot start this run")
        report.update(status="running", started_at=time.time())
        write_json(report_path, report)

    stop_at = report["started_at"] + settings["max_minutes"] * 60
    pending_path = run_directory / "pending.json"
    proposal_limit = settings["max_programs"] - 1
    while pending_path.exists() or (
        len(report["candidates"]) < proposal_limit and time.time() < stop_at
    ):
        if pending_path.exists():
            submit_pending_proposal(client, run_directory, report, replay, baseline_hits, stop_at)
            continue
        response = client.acquire_programs(experiment, 1)
        if response is None:
            raise RuntimeError("Could not poll Google. Rerun the same command to continue.")
        programs = response.get("programs", [])
        if programs:
            program, = programs
            program["lockToken"] = program.get("lockToken") or response.get("lockToken")
            if not program["lockToken"]:
                raise RuntimeError("Google did not provide an evaluation lock")
            write_json(pending_path, {"program": program, "acquired_at": time.time()})
            continue
        status = client.get_alpha_evolve_experiment(experiment)
        if not status:
            raise RuntimeError("Google did not return experiment status")
        if status.get("state") in {"COMPLETED", "FAILED", "PAUSED"}:
            report["status"] = status["state"].lower()
            break
        time.sleep(10)
    if report["status"] == "running":
        reached_limit = len(report["candidates"]) == proposal_limit
        report["status"] = "candidate_limit" if reached_limit else "time_limit"
    write_json(report_path, report)
    print(f"Saved {arm} search to {run_directory}", flush=True)


# Tune one proposal and send its score.
def submit_pending_proposal(client, run_directory, report, replay, baseline_hits, stop_at):
    pending_path = run_directory / "pending.json"
    pending = read_json(pending_path)
    program = pending["program"]
    if any(row["program"] == program["name"] for row in report["candidates"]):
        pending_path.unlink()
        return
    # Save the score first so a retry can reuse it.
    if "evaluation" not in pending:
        evaluate_until = min(stop_at, pending["acquired_at"] + report["evaluation_minutes"] * 60)
        deadline = time.monotonic() + evaluate_until - time.time()
        evaluation, record = score_proposal(
            program, run_directory, replay, baseline_hits, report["tuning_trials"], deadline,
        )
        pending.update(evaluation=evaluation, record=record)
        write_json(pending_path, pending)

    upload_score(client, report["experiment"], program, pending["evaluation"])
    report["candidates"].append({"program": program["name"], **pending["record"]})
    write_json(run_directory / "run.json", report)
    pending_path.unlink()
    score = pending["record"]["score"]
    proposal_number = len(report["candidates"])
    print(f"{report['arm']}: submitted candidate {proposal_number} ({score:+,} eligible hits)", flush=True)


def score_proposal(program, run_directory, replay, baseline_hits, tuning_trials, deadline):
    candidate_id = hashlib.sha256(program["name"].encode()).hexdigest()
    try:
        source = source_from_program(program)
        result = tune_and_score_rule(
            source, run_directory, replay, baseline_hits, tuning_trials, deadline
        )
    except CandidateError as error:
        write_json(run_directory / f"failed-{candidate_id}.json", {"reason": str(error)})
        feedback = [{
            "label": "Evaluation failed",
            "text": "Could not compile or replay the policy on the synthetic requests.",
        }]
        return cloud_scores(INVALID_SCORE, feedback), {"source_sha256": None, "score": INVALID_SCORE}

    feedback = None
    if result["settings"]:
        feedback = [{"label": "Tuned settings", "text": json.dumps(result["settings"], sort_keys=True)}]
    record = {key: value for key, value in result.items() if key != "replay"}
    return cloud_scores(result["score"], feedback), record


def tune_and_score_rule(source, run_directory, replay, baseline_hits, tuning_trials, deadline):
    source_hash = hashlib.sha256(source.encode()).hexdigest()
    result_path = run_directory / f"{source_hash}.json"
    if result_path.exists():
        return read_json(result_path)

    (run_directory / f"{source_hash}.cpp").write_text(source)
    tuned_source, best, count = tune_policy(
        source, tuning_trials, run_directory / f"trials-{source_hash}.json", replay, deadline
    )
    tuned_hash = hashlib.sha256(tuned_source.encode()).hexdigest()
    (run_directory / f"{tuned_hash}.cpp").write_text(tuned_source)
    result = {
        "score": best["replay"]["totals"]["credited_hits"] - baseline_hits,
        "source_sha256": tuned_hash,
        "proposal_sha256": source_hash,
        "settings": best["settings"],
        "trials": count,
        "replay": best["replay"],
    }
    write_json(result_path, result)
    return result


def source_from_program(program):
    files = program.get("content", {}).get("files", [])
    if len(files) != 1 or files[0].get("path") != SOURCE_NAME:
        raise CandidateError("Expected exactly one policy file")
    source = files[0].get("content")
    if not isinstance(source, str):
        raise CandidateError("Missing policy source")
    candidate_body(source)
    return source


# Google Cloud requests.
def make_cloud_client():
    import requests
    from alpha_evolve.client import AlphaEvolveClient

    class ProjectClient(AlphaEvolveClient):
        def _get_headers(self):
            return {**super()._get_headers(), "x-goog-user-project": self.project_id}

        def _post_request(self, url, data):
            try:
                response = requests.post(url, headers=self._get_headers(), json=data, timeout=90)
                response.raise_for_status()
                return response.json() if response.content else {}
            except requests.RequestException as error:
                http_status = error.response.status_code if error.response is not None else None
                print(f"Google request failed ({http_status or type(error).__name__})", flush=True)
                return None

    return ProjectClient(
        project_id=os.environ["PROJECT_ID"], engine=os.environ["GE_APP_ID"],
        location=os.environ["LOCATION"], collection="default_collection",
        assistant="default_assistant", base_url="discoveryengine.googleapis.com",
    )


def register_search(client, arm, source, run_directory, settings, baseline_hits, starting_hits):
    from alpha_evolve.experiment import AlphaEvolveExperiment

    (run_directory / "starting-policy.cpp").write_text(source)
    experiment = AlphaEvolveExperiment(client, lambda _: {}, settings["max_programs"])
    prompt = PROMPT + (TUNING_INSTRUCTIONS if settings["tuning_trials"] > 1 else "")
    experiment.create_experiment({
        "title": f"RANCHO admission ({arm} seed)",
        "problem_description": prompt,
        "program_language": "cpp",
        "run_settings": {
            "max_programs": settings["max_programs"],
            "concurrency": 1,
            "max_duration": f"{settings['max_minutes'] * 60}s",
        },
        "generation_settings": {"models": [{"name": settings["model"], "weight": 1.0}]},
        "evolution_settings": {"parent_sampling_config": {
            "pareto_sampling_config": {"pareto_sampling_probability": 0.0}
        }},
    })
    seed_score = starting_hits - baseline_hits
    experiment.create_initial_program({
        "content": {"files": [{"path": SOURCE_NAME, "content": source}]},
        "evaluation": cloud_scores(seed_score),
    })
    if not experiment.initial_program:
        raise RuntimeError("Google rejected the starting policy")
    report = {
        **settings,
        "experiment": experiment.experiment_name,
        "arm": arm,
        "seed_score": seed_score,
        "status": "starting",
        "candidates": [],
    }
    write_json(run_directory / "run.json", report)
    return report


def upload_score(client, experiment, program, evaluation):
    import requests

    endpoint = client.get_alpha_evolve_experiment_endpoint(experiment) + ":submitProgramsEvaluations"
    submission = {"program": program["name"], "lockToken": program["lockToken"], "evaluation": evaluation}
    for pause in (0, 2, 4, 8):
        time.sleep(pause)
        try:
            response = requests.post(
                endpoint, headers=client._get_headers(),
                json={"evaluationSubmissions": [submission]}, timeout=25,
            )
            if response.ok:
                return
            saved = client.get_alpha_evolve_program(program["name"]) or {}
            if saved.get("state") == "COMPLETED":
                if saved.get("evaluation", {}).get("scores") == evaluation["scores"]:
                    return
                raise RuntimeError("Google stored a different score for this program")
            if response.status_code < 500 and response.status_code not in {408, 429}:
                break
        except requests.RequestException:
            continue
    raise RuntimeError("Google did not accept the score. Rerun the same command to retry the saved upload.")


def cloud_scores(value, feedback=None):
    evaluation = {"scores": {"scores": [{"metric": METRIC, "score": value}]}}
    if feedback:
        evaluation["insights"] = {"insights": feedback}
    return evaluation


# Prompt sent with each starting rule.
PROMPT = """Choose whether to write the offered suffix to flash. Maximize total eligible
hits in both cache tiers under a hard flash write budget. The evaluator
handles cache state and budget enforcement. You can use online per-offer state.
Return only a C++ policy inside the existing editable block.

Implement PolicyResult decide_offer(const OfferInput &offer).
OfferInput fields:
  int64_t distinct_blocks, write_cost, earlier_reuse;
  int64_t now_us, start_us, end_us, budget, spent, refresh_offers, history_offers;
  double prediction, tie_coin;
prediction is expected future reads per offered block. earlier_reuse counts
earlier eligible reads of distinct offered blocks that HBM alone would miss.
Time fields are microseconds relative to the trace. Use them for elapsed time
and pacing. tie_coin is a deterministic uniform draw between zero and one.
Decisions are made before updating the history for the current offer. Each
offer can be recorded. The spent field includes completed writes only.

PolicyResult fields in order:
  double score, cutoff, tie_probability;
  uint64_t cutoff_ready, wants_write;
Use finite scores for positive-cost offers, probability in [0,1] and flags
0 or 1. A ready policy may admit or reject paid writes. The last field sets the
paid-write decision. The host handles empty suffixes, free writes and the hard
budget. Common C++ headers algorithm, array, cmath, cstdint, limits and vector
are already provided. Work within the one editable block. Use no preprocessor,
inline assembly, file access, system calls or dependencies. Use statistics
available online and avoid rules tied to specific trace timestamps or seeds.
"""
TUNING_INSTRUCTIONS = """
Expose numerical choices you want the local evaluator to tune with declarations
like `constexpr double cutoff_factor = 0.5; // TUNE 0.0 1.0` or
`constexpr int64_t refresh_period = 1000; // TUNE 500 2000`.
Use one declaration per line with a unique name, a valid default and finite
bounds. The evaluator tests the defaults and samples inside those bounds while
holding the policy logic fixed. The score uses the best tested settings. Read
the tuned settings in evaluation feedback before proposing another change.
"""


if __name__ == "__main__":
    main()
