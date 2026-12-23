"""The two fixes' tables, from the seasons that two_fixes.py saved in runs/experiments/.

    python experiments/summarise.py

writes settings.csv (each setting's results a season), paired.csv (each setting against the main policy, seed by seed)
and forecast.csv (the P90 weeks before and after each correction), and prints them. The statistics are the paper's:
means with 95% t intervals, a two-sided sign test on the seeds that differ, exact 95% intervals for shares, and, since
the zones of one season may not be independent, a second interval from resampling the seasons.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np                                                           # noqa: E402
import pandas as pd                                                          # noqa: E402
from scipy import stats                                                      # noqa: E402

from two_fixes import NEW_SEEDS, OUT_DIR, SEEDS, SETTINGS, percentile_week    # noqa: E402

WEEKS = 52
TARGET = 90                                  # percent of zones that should be free by their P90 week
CRITICAL = "released with mines (critical)"
MEASURES = (CRITICAL, "mine areas not flagged, in zones declared free (critical)", "zones declared free",
            "km² in zones declared free", "mine areas cleared", "areas released", "visits",
            "clearances on land without mines")
BASE = "main policy"
RESAMPLES = 100_000


# ---- statistics -----------------------------------------------------------------------------------------------------
def t_interval(values):
    """The mean and its 95% interval from the t distribution."""
    x = np.asarray(values, float)
    mean = x.mean()
    half = 0.0 if np.allclose(x, x[0]) else stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(mean), float(mean - half), float(mean + half)


def exact_interval(k, n):
    """The exact (Clopper-Pearson) 95% interval of the share k of n."""
    low = 0.0 if k == 0 else stats.beta.ppf(0.025, k, n - k + 1)
    high = 1.0 if k == n else stats.beta.ppf(0.975, k + 1, n - k)
    return float(low), float(high)


def season_interval(counts):
    """A 95% interval of a share from resampling whole seasons, each given as (free, dated)."""
    counts = np.asarray(counts, float)
    pick = np.random.default_rng(20261223).integers(0, len(counts), (RESAMPLES, len(counts)))
    free, dated = counts[pick, 0].sum(axis=1), counts[pick, 1].sum(axis=1)
    return tuple(float(v) for v in np.percentile(free[dated > 0] / dated[dated > 0], [2.5, 97.5]))


def sign_test(higher, lower):
    """The two-sided sign test on the seeds that differ."""
    n = higher + lower
    return 1.0 if n == 0 else float(stats.binomtest(min(higher, lower), n, 0.5).pvalue)


# ---- the settings ---------------------------------------------------------------------------------------------------
def values(records, name, measure):
    """A measure of a setting, by seed."""
    return {r["seed"]: r["metrics"][measure] for r in records if r["policy"] == name}


def names(records):
    return list(dict.fromkeys(r["policy"] for r in records))


def season_table(records):
    rows = []
    for name in names(records):
        for measure in MEASURES:
            x = list(values(records, name, measure).values())
            mean, low, high = t_interval(x)
            rows.append({"setting": name, "measure": measure, "seasons": len(x), "mean": mean, "low": low, "high": high,
                         "min": min(x), "max": max(x)})
    return pd.DataFrame(rows)


def paired_table(records, base=BASE):
    """Each setting minus the base on the same seeds."""
    rows = []
    for name in names(records):
        if name == base:
            continue
        for measure in MEASURES:
            ours, theirs = values(records, name, measure), values(records, base, measure)
            d = np.array([ours[s] - theirs[s] for s in sorted(ours.keys() & theirs.keys())], float)
            mean, low, high = t_interval(d)
            up, down = int((d > 0).sum()), int((d < 0).sum())
            p = sign_test(up, down)
            rows.append({"setting": name, "measure": measure, "difference": mean, "low": low, "high": high,
                         "min": d.min(), "max": d.max(), "higher": up, "same": len(d) - up - down, "lower": down,
                         "p": p, "improvement": (high < 0 and p < 0.05) if measure == CRITICAL else None})
    return pd.DataFrame(rows)


def choose(records):
    """The setting to run again on the new seeds: the fewest areas released with mines; of those within 0.1 a season
    of the fewest, the one that declares most zones free."""
    mean = {n: (np.mean(list(values(records, n, CRITICAL).values())),
                np.mean(list(values(records, n, "zones declared free").values())))
            for n in names(records) if n != BASE}
    fewest = min(m for m, _ in mean.values())
    close = [n for n, (m, _) in mean.items() if m <= fewest + 0.1 + 1e-9]
    return max(close, key=lambda n: mean[n][1])


# ---- the forecast's correction ----------------------------------------------------------------------------------------
def date(zone, later=0, level=90.0):
    """A zone's corrected P90 week, or None if it falls after the season."""
    week = percentile_week(zone["draws"], level)
    return None if week is None or week + later > WEEKS else week + later


def coverage(zones, later=0, level=90.0):
    """(zones free by their corrected week, zones that have one)."""
    dated = [(z["free"], date(z, later, level)) for z in zones]
    dated = [(free, week) for free, week in dated if week is not None]
    return sum(free is not None and free <= week for free, week in dated), len(dated)


def holds(free, dated):
    return 100 * free >= TARGET * dated


def fit_later(zones):
    """The smallest whole number of weeks to add to every P90 week that makes 90% of the dated zones free by it."""
    return next(later for later in range(WEEKS + 1) if holds(*coverage(zones, later=later)))


def fit_surer(zones):
    """The lowest percentile of the draws, from the 90th in half steps, that does the same; the 100th if none does."""
    levels = np.arange(90, 100.5, 0.5)
    return float(next((level for level in levels if holds(*coverage(zones, level=level))), 100.0))


FITS = {"later": (fit_later, "later"), "surer": (fit_surer, "level")}


def argument(fit):
    return next(name for f, name in FITS.values() if f is fit)


def tested(record, week, **correction):
    """One season's forecast of a week under a correction: zones free by their week, zones with one, and by how many
    weeks in all the dates moved."""
    zones = record["zones"][str(week)]
    free, dated = coverage(zones, **correction)
    moved = sum(date(z, **correction) - date(z) for z in zones if date(z, **correction) is not None)
    return {"seed": record["seed"], "free": free, "dated": dated, "moved": moved}


def leave_one_out(records, week, fit):
    """Each season's forecast under the correction fitted on all the other seasons."""
    rows = []
    for left_out in records:
        value = fit([z for r in records if r is not left_out for z in r["zones"][str(week)]])
        rows.append({**tested(left_out, week, **{argument(fit): value}), "fitted": value})
    return rows


def forecast_table(first, again):
    """The P90 weeks of the main policy's forecasts, as made and corrected: on the replay's seeds with each season
    left out of its own fit, and on the new seeds with the fit on all the replay's seeds."""
    first, again = ([r for r in records if r["policy"] == BASE] for records in (first, again))
    rows = []
    for week in (1, 27):
        for seeds, records in (("0 to 19", first), ("20 to 39", again)):
            if not records:
                continue
            for correction in ("none", *FITS):
                if correction == "none":
                    out = [{**tested(r, week), "fitted": None} for r in records]
                elif records is first:
                    out = leave_one_out(first, week, FITS[correction][0])
                else:
                    fit = FITS[correction][0]
                    value = fit([z for r in first for z in r["zones"][str(week)]])
                    out = [{**tested(r, week, **{argument(fit): value}), "fitted": value} for r in records]
                free, dated = sum(r["free"] for r in out), sum(r["dated"] for r in out)
                fitted = sorted({r["fitted"] for r in out if r["fitted"] is not None})
                low, high = exact_interval(free, dated) if dated else (None, None)
                s_low, s_high = season_interval([(r["free"], r["dated"]) for r in out]) if dated else (None, None)
                rows.append({"seeds": seeds, "forecast week": week, "correction": correction,
                             "fitted": " to ".join(f"{v:g}" for v in dict.fromkeys((fitted[0], fitted[-1])))
                             if fitted else "", "free": free, "dated": dated, "share": free / dated if dated else None,
                             "low": low, "high": high, "low (seasons)": s_low, "high (seasons)": s_high,
                             "dated a season": dated / len(records), "weeks later": sum(r["moved"] for r in out) / dated
                             if dated else None, "corrected": None if low is None else low <= TARGET / 100 <= high})
    return pd.DataFrame(rows)


# ---- the tables -------------------------------------------------------------------------------------------------------
def write_tables(first, again, chosen, out_dir):
    """The three tables, as CSV files and on the screen. `first` holds the replay's seeds, `again` the new ones, on
    which the main policy and the `chosen` setting ran."""
    stopped = sum(r["metrics"]["plans stopped by the solver's time limit"] > 0 for r in first + again)
    print(f"{len(first)} seasons on seeds 0 to 19 and {len(again)} on seeds 20 to 39, {stopped} of them with a plan "
          f"stopped by the solver's time limit; the rule for the new seeds chooses: {chosen}")
    def both(table):
        parts = [table(first).assign(seeds="0 to 19")]
        if again:
            parts.append(table(again).assign(seeds="20 to 39"))
        frame = pd.concat(parts, ignore_index=True)
        return frame[["seeds", *[c for c in frame if c != "seeds"]]]

    tables = {"settings": both(season_table), "paired": both(paired_table), "forecast": forecast_table(first, again)}
    for name, frame in tables.items():
        frame.round(4).to_csv(Path(out_dir) / f"{name}.csv", index=False, lineterminator="\n")
        print(f"\n{name}.csv\n{frame.round(2).to_string(index=False)}")
    return tables


def main():
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT_DIR.glob("*__seed*.json"))]
    if len({r["method"] for r in records}) != 1:
        raise SystemExit("The saved seasons were not all made by the same code: run two_fixes.py first.")
    order = {name: i for i, name in enumerate(SETTINGS)}
    records.sort(key=lambda r: (order[r["policy"]], r["seed"]))
    first, again = ([r for r in records if r["seed"] in seeds] for seeds in (SEEDS, NEW_SEEDS))
    write_tables(first, again, choose(first), OUT_DIR)


if __name__ == "__main__":
    main()
