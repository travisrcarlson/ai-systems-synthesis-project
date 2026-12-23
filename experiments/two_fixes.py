"""Two fixes that the paper's failures point to, tested in the season replay.

The paper (Evaluation and Reflection) names a change for each failure without testing it. This file tests two of them:
- stricter rules for cancelling land: every area with mines that the main policy released by decision was cancelled
  after visits that found nothing. Four stricter settings run beside the main policy, on the replay's 20 seeds;
- a correction for the forecast's P90 weeks, which came too early: each forecast's draws are kept, zone by zone, so
  that summarise.py can fit a correction on some seasons and test it on the others.

The settings, the measures and the rules for calling a fix an improvement were written down before any result
(experiments/README.md). The `twin/` package is not changed: this file runs it with other national criteria, and wraps
the coded decision for the one rule the package does not have, a second visit before any cancellation.

    python experiments/two_fixes.py

runs the seasons that are not saved yet in `runs/experiments/`, in parallel worker processes (set N_JOBS to choose how
many), then writes the tables. It calls no language model and needs no key.
"""
import hashlib
import json
import math
import os
import sys
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np                                                           # noqa: E402

from twin import evaluate, forecast, layers, prioritise, rules, season       # noqa: E402
from twin import factors as factors_mod                                      # noqa: E402
from twin import field as field_mod                                          # noqa: E402
from twin.agent import write_whole                                           # noqa: E402
from twin.checker import ReportChecker                                       # noqa: E402
from twin.config import MODELS_DIR, RUNS_DIR, Criteria, Season               # noqa: E402

OUT_DIR = RUNS_DIR / "experiments"
SEEDS = evaluate.SEEDS                      # the replay's 20 seeds, 0 to 19
NEW_SEEDS = tuple(range(20, 40))            # 20 seeds that no earlier result used, for the confirmation


@dataclass(frozen=True)
class Setting:
    """The pilot's criteria for cancelling land by non-technical survey."""
    sources: int = 2           # reliable first-hand sources needed
    min_years: int = 5         # years of safe use each must report
    min_visits: int = 1        # visits an area must have had before it can be cancelled


SETTINGS = {
    "main policy": Setting(),
    "three sources": Setting(sources=3),
    "ten years": Setting(min_years=10),
    "second visit": Setting(min_visits=2),
    "all three": Setting(sources=3, min_years=10, min_visits=2),
}
_SETUP = {}


# ---- the stricter rule ----------------------------------------------------------------------------------------------
@contextmanager
def cancel_rule(min_visits):
    """While this is open, the coded decision turns a cancellation before visit `min_visits` into another visit.

    The reviewer and the planning factors both take the coded decision from here, so the planner and the forecaster
    know the rule they plan under. Both names are put back on the way out, so nothing carries over to the next season
    that the same process runs.
    """
    original = rules.reference_decision, factors_mod.reference_decision
    coded = original[0]

    def decide(items, key, criteria):
        outcome, register, result = coded(items, key, criteria)
        if outcome == "CANCEL" and rules.visits_of(items) < min_visits:
            return "FURTHER_NTS", register, rules.rule_check("FURTHER_NTS", register, items, criteria)
        return outcome, register, result

    if min_visits > 1:
        rules.reference_decision = factors_mod.reference_decision = decide
    try:
        yield
    finally:
        rules.reference_decision, factors_mod.reference_decision = original


# ---- the forecast's draws ---------------------------------------------------------------------------------------------
class RecordingForecaster(forecast.CompletionForecaster):
    """The twin's forecaster, unchanged, which also keeps each zone's draws."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.kept = {}

    def simulate(self, view, week, plan, zones, chances, ranks=None):
        result = super().simulate(view, week, plan, zones, chances, ranks)
        self.kept[week] = (list(zones), result["completion"].copy())
        return result


def counted(draws):
    """A zone's draws as [week, how many] pairs in order, with None for "after the season" last."""
    weeks, counts = np.unique(draws, return_counts=True)
    return [[int(w) if np.isfinite(w) else None, int(n)] for w, n in zip(weeks, counts)]


def percentile_week(draws, level):
    """The first week by which `level` percent of the draws are complete, or None if that is after the season (the
    forecaster's own definition: no interpolation)."""
    need = math.ceil(round(level * sum(n for _, n in draws) / 100, 9))
    so_far = 0
    for week, n in draws:
        so_far += n
        if so_far >= need:
            return week
    return None


# ---- one season ---------------------------------------------------------------------------------------------------------
def setup(name):
    """What a season needs under a setting, as `evaluate.setup` builds it for the main policy: the twin with the
    setting's criteria, the fitted risk models, and the planning factors and the report checker made under the same
    rule. Built once per process."""
    if name in _SETUP:
        return _SETUP[name]
    setting = SETTINGS[name]
    criteria = replace(Criteria(), sources=setting.sources, min_years=setting.min_years)
    twin, truth, _ = layers.build_twin(criteria, Season())
    models = prioritise.RiskModels(twin, truth)
    if not models.saved(MODELS_DIR):
        raise RuntimeError("the fitted risk models are missing from models/")
    models.load(MODELS_DIR)
    with cancel_rule(setting.min_visits):
        factors = factors_mod.planning_factors(twin, criteria)
        clean = season.SeasonRun(twin, field_mod.Field(twin, truth, seed=evaluate.CHECKER_SEED), models, factors,
                                 policy=season.Policy(), forecast_weeks=()).run()
    checker = ReportChecker().fit([r for r in clean.checks["features"] if r is not None])
    _SETUP[name] = SimpleNamespace(twin=twin, truth=truth, models=models, factors=factors, checker=checker)
    return _SETUP[name]


def run_case(name, seed, out_dir=None, method=None):
    """One season under a setting, as `evaluate.record` keeps it, with each zone's draws in both forecasts and the
    week it was declared free (None: not this season)."""
    s = setup(name)
    with cancel_rule(SETTINGS[name].min_visits):
        run = season.SeasonRun(s.twin, field_mod.Field(s.twin, s.truth, seed=seed), s.models, s.factors,
                               policy=season.Policy(), checker=s.checker, forecast_weeks=evaluate.FORECAST_WEEKS)
        run.forecaster = RecordingForecaster(s.factors, draws=run.forecaster.draws)
        result = run.run()
    record = evaluate.record(result, name, None, seed)
    free = result.zone_state["free_week"]
    record["zones"] = {
        str(week): [{"zone": z, "draws": counted(completion[:, i]), "free": int(free[z]) if free[z] > 0 else None}
                    for i, z in enumerate(zones)]
        for week, (zones, completion) in run.forecaster.kept.items()}
    record["method"] = method
    if out_dir:
        save(record, out_dir)
    return record


# ---- the records ----------------------------------------------------------------------------------------------------------
def method():
    """A checksum of everything that shapes a season here: what shapes the replay's, and this file."""
    code = Path(__file__).read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(evaluate.method_sha().encode() + code).hexdigest()


def path_of(name, seed, out_dir):
    return Path(out_dir) / f"{name.replace(' ', '_')}__seed{seed:02d}.json"


def save(record, out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    write_whole(path_of(record["policy"], record["seed"], out_dir), json.dumps(record, ensure_ascii=False))


def read(name, seed, out_dir, method):
    """A saved season, if it was made by the same method."""
    path = path_of(name, seed, out_dir)
    if not path.exists():
        return None
    record = json.loads(path.read_text(encoding="utf-8"))
    return record if record.get("method") == method else None


def run_all(cases, n_jobs=1, out_dir=OUT_DIR, verbose=True):
    """Run the cases, each (setting, seed), or read back those already saved by the same method. A stopped run
    resumes, since each season is saved as it finishes. Returns the records in the order of the cases."""
    made_by = method()
    todo = [c for c in cases if read(*c, out_dir, made_by) is None]
    if verbose:
        print(f"{len(cases) - len(todo)} of {len(cases)} seasons read from {out_dir}; {len(todo)} to run", flush=True)
    if n_jobs > 1 and len(todo) > 1:
        from joblib import Parallel, delayed
        Parallel(n_jobs=n_jobs, verbose=5 if verbose else 0)(
            delayed(run_case)(name, seed, out_dir, made_by) for name, seed in todo)
    else:
        for i, (name, seed) in enumerate(todo, start=1):
            run_case(name, seed, out_dir, made_by)
            if verbose:
                print(f"  {i} of {len(todo)}: {name}, seed {seed}", flush=True)
    return [json.loads(path_of(*c, out_dir).read_text(encoding="utf-8")) for c in cases]


def main():
    import summarise
    n_jobs = int(os.environ.get("N_JOBS", evaluate.default_jobs()))
    first = run_all([(name, seed) for name in SETTINGS for seed in SEEDS], n_jobs)
    chosen = summarise.choose(first)
    print(f"Chosen for the new seeds: {chosen}", flush=True)
    again = run_all([(name, seed) for name in ("main policy", chosen) for seed in NEW_SEEDS], n_jobs)
    summarise.write_tables(first, again, chosen, OUT_DIR)


if __name__ == "__main__":
    # run as the module, so that the worker processes import it rather than receive a copy without its cache
    import two_fixes
    two_fixes.main()
