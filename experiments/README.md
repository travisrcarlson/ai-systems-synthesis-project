# Two fixes, tested

The paper's evaluation names a fix for each failure it found. This folder tests two of them in the season replay. It sits beside the `twin/` package and changes nothing in it.

The settings, the measures and the rules for calling a fix an improvement were fixed before any result, and are kept below as they were written. The commit that adds them comes before the one that adds the results.

## Test A: stricter rules for cancelling land
**The failure.** Every area with mines that the main policy released by decision (1.40 a season) was cancelled after visits that found nothing. In the simulated field, a visit to mined land finds nothing 15% of the time and can then return first-hand reports of safe use, which meet the pilot's criteria for cancelling.

**The settings**, each on the replay's 20 seeds (0 to 19), with everything else as in the main policy:

| Setting | Reliable first-hand sources | Years of safe use each | Visits before cancelling |
|---|---|---|---|
| Main policy | 2 | 5 | 1 |
| Three sources | **3** | 5 | 1 |
| Ten years | 2 | **10** | 1 |
| Second visit | 2 | 5 | **2** |
| All three | **3** | **10** | **2** |

The package already has the first two settings. For the second visit, `two_fixes.py` wraps the coded decision, so that a cancellation before the second visit becomes another visit. The planning factors and the report checker are made again for each setting, since the planner and the forecaster must know the rule they plan under.

**The measures**, a season: areas released with mines by decision; then the price, in zones declared free and their km², mine areas cleared, areas released, survey visits, and clearances on land without mines; and the other safety measure, unflagged mine areas released with their zones.

**The rule.** A setting counts as an improvement if its difference from the main policy in areas released with mines, seed by seed, has a 95% interval wholly below zero and a two-sided sign test gives *p* < .05. Every setting is reported.

**The confirmation.** The setting with the fewest areas released with mines (of those within 0.1 a season of the fewest, the one that declares most zones free) runs again beside the main policy on 20 new seeds (20 to 39), which no earlier result used.

## Test B: a correction for the forecast's P90 weeks
**The failure.** Of the zones that the main policy's first forecasts gave a P90 week, 71% were free by it, against about 90% if the forecast were calibrated.

**Two corrections**, each fitted on 19 seasons and tested on the one left out, in turn:

- **Later:** the smallest whole number of weeks which, added to every P90 week, makes at least 90% of the fitting seasons' zones free by the new week. A zone whose new week falls after week 52 gets no date.
- **Surer:** the lowest percentile of the forecast's 200 draws, from the 90th to the 100th in half steps, that does the same.

**The measures**, for the forecasts of weeks 1 and 27: the share of zones free by the corrected week in the left-out seasons, with an exact 95% interval and one from resampling the seasons; how many zones a season still get a date; and how much later the dates are.

**The rule.** The forecast counts as corrected if the exact interval includes 90%. The correction fitted on seeds 0 to 19 is then applied, unchanged, to the 20 new seeds.

## How to run
With the main environment (`requirements.txt`), from the repository's root:

```
python experiments/two_fixes.py
```

It runs the seasons that are not saved yet in `runs/experiments/`, in worker processes (`N_JOBS`, as for the replay), and writes the tables there. It calls no language model and needs no key. As in the replay, a saved season is used again only if the code, the rules, the models, the data and the libraries' versions are the same; a stopped run resumes. `python experiments/summarise.py` makes the tables again from the saved seasons, and `python experiments/test_two_fixes.py` runs the tests.
