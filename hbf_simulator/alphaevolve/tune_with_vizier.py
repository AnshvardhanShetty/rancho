"""Tune a saved C++ rule on the public synthetic replay using OSS Vizier.

Every trial uses the same requests, seeds and write cap. The scores describe
the synthetic tuning window; the recorded-trace experiment is reported separately.
"""

import argparse
from pathlib import Path
import tempfile

import jax
from vizier import algorithms, pyvizier as vz
from vizier.algorithms import designers

from .evaluate import POLICY_DIRECTORY, evaluate, prepare_synthetic_requests
from .tune_policy import apply_settings, read_tuning_ranges


def suggest_settings(problem, completed):
    """Use all measured hit counts to propose one new combination of settings."""
    designer = designers.VizierGPBandit(problem, rng=jax.random.PRNGKey(len(completed)))
    designer.update(algorithms.CompletedTrials(completed), algorithms.ActiveTrials())
    return designer.suggest(count=1)[0].parameters.as_dict()


def tune(source, trial_count, inputs):
    parameters = read_tuning_ranges(source)
    if not parameters:
        raise ValueError("The policy needs at least one // TUNE range")

    problem = vz.ProblemStatement()
    problem.metric_information.append(vz.MetricInformation(
        name="hits", goal=vz.ObjectiveMetricGoal.MAXIMIZE))
    ranges = problem.search_space.root
    for parameter in parameters:
        if isinstance(parameter.default, int):
            ranges.add_int_param(parameter.name, parameter.low, parameter.high)
        else:
            ranges.add_float_param(parameter.name, parameter.low, parameter.high)

    settings = {p.name: p.default for p in parameters}
    completed = []
    for trial_number in range(1, trial_count + 1):
        if completed:
            settings = suggest_settings(problem, completed)
        rule = apply_settings(source, parameters, settings)
        counts = evaluate(rule, inputs)["totals"]
        hits = counts["credited_hits"]
        observation = vz.Trial(id=trial_number, parameters=settings)
        observation.complete(vz.Measurement(metrics={"hits": hits}))
        completed.append(observation)
        print(f"Trial {trial_number}: {hits}/{counts['eligible_first_distinct']} eligible hits, "
              f"{counts['writes']} blocks written", flush=True)
        print(f"  {settings}", flush=True)

    best = max(completed, key=lambda trial: trial.final_measurement.metrics["hits"].value)
    print(f"Best measured settings (trial {best.id}): {best.parameters.as_dict()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=POLICY_DIRECTORY / "first_generated.cpp")
    parser.add_argument("--trials", type=int, default=5, help="Total settings, including defaults")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be at least one")
    jax.config.update("jax_enable_x64", True)
    with tempfile.TemporaryDirectory() as directory:
        inputs = Path(directory)
        prepare_synthetic_requests(inputs)
        tune(args.policy.read_text(), args.trials, inputs)


if __name__ == "__main__":
    main()
