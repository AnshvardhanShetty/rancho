"""Try a bounded set of numeric settings for one admission rule.

The candidate declares which constants can change and their ranges. The tuner
uses the same deterministic sampler for every rule and never changes its logic.
"""

from dataclasses import dataclass
import math
import random
import re
import time

from .evaluate import CandidateError, read_json, write_json


NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
TUNABLE = re.compile(
    rf"^[ \t]*constexpr[ \t]+(?P<kind>double|int64_t)[ \t]+"
    rf"(?P<name>[A-Za-z_]\w*)[ \t]*=[ \t]*(?P<default>{NUMBER})[ \t]*;"
    rf"[ \t]*// TUNE[ \t]+(?P<low>{NUMBER})[ \t]+(?P<high>{NUMBER})[ \t]*$",
    re.MULTILINE | re.ASCII,
)


@dataclass(frozen=True)
class Tunable:
    name: str
    default: int | float
    low: int | float
    high: int | float
    start: int
    end: int

    def sample(self, sampler):
        """Draw a value of the same type as the declared constant."""
        if isinstance(self.default, int):
            return sampler.randint(self.low, self.high)
        return sampler.uniform(self.low, self.high)


def tunables(source):
    """Read declarations and reject ambiguous or unsupported ranges."""
    declarations = list(TUNABLE.finditer(source))
    if len(declarations) != len(re.findall(r"// TUNE\b", source)):
        raise CandidateError("Use a constexpr declaration followed by // TUNE <min> <max>")
    names = set()
    parameters = []
    for declaration in declarations:
        name = declaration["name"]
        if name in names:
            raise CandidateError(f"Duplicate tuning parameter {name}")
        names.add(name)
        integer = declaration["kind"] == "int64_t"
        if re.fullmatch(r"[+-]?0[0-9]+", declaration["default"]):
            raise CandidateError(f"Use a decimal default for {name}")
        try:
            convert = int if integer else float
            default, low, high = (convert(declaration[key]) for key in ("default", "low", "high"))
        except (ValueError, OverflowError) as error:
            raise CandidateError(f"Invalid tuning value for {name}") from error
        if integer and (low < -(2**63 - 1) or high > 2**63 - 1):
            raise CandidateError(f"Tuning range for {name} exceeds int64_t")
        if not (low <= default <= high and low < high and math.isfinite(high - low)):
            raise CandidateError(f"Invalid tuning range for {name}")
        start, end = declaration.span("default")
        parameters.append(Tunable(name, default, low, high, start, end))
    return parameters


def trial_settings(parameters, limit):
    """Try defaults first, then sample distinct settings. A fixed rule runs once."""
    ordered = sorted(parameters, key=lambda parameter: parameter.name)
    defaults = tuple(parameter.default for parameter in ordered)
    names = [parameter.name for parameter in ordered]
    yield dict(zip(names, defaults))
    if limit == 1 or not ordered:
        return

    sampler = random.Random(0)
    seen = {defaults}
    for _ in range(16 * limit):
        values = tuple(parameter.sample(sampler) for parameter in ordered)
        if values in seen:
            continue
        seen.add(values)
        yield dict(zip(names, values))
        if len(seen) == limit:
            return


def apply_settings(source, parameters, settings):
    """Change exactly the numeric literals listed in the settings."""
    for parameter in reversed(parameters):
        value = settings[parameter.name]
        if value != parameter.default:
            source = source[:parameter.start] + repr(value) + source[parameter.end:]
    return source


def tune_policy(source, limit, trial_log, replay, deadline):
    """Save each trial and return the best settings, with earlier trials winning ties."""
    parameters = tunables(source) if limit > 1 else []
    trials = read_json(trial_log) if trial_log.exists() else []
    for index, settings in enumerate(trial_settings(parameters, limit)):
        if index < len(trials):
            if trials[index]["settings"] != settings:
                raise ValueError("Saved tuning settings do not match this search")
            continue
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        trial = {"settings": settings}
        try:
            trial["replay"] = replay(apply_settings(source, parameters, settings), remaining)
        except CandidateError as error:
            trial["reason"] = str(error)
        trials.append(trial)
        write_json(trial_log, trials)

    valid = [trial for trial in trials if "replay" in trial]
    if not valid:
        reason = trials[0]["reason"] if trials else "No time left for an evaluation"
        raise CandidateError(reason)
    best = max(valid, key=lambda trial: trial["replay"]["totals"]["credited_hits"])
    tuned_source = apply_settings(source, parameters, best["settings"])
    return tuned_source, best, len(trials)
