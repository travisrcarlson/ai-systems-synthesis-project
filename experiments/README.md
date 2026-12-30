# Two fixes, tested

The supplement's Table S12 names the change each failure case points to. This folder tests two of them in the season replay. It sits beside the `twin/` package and changes nothing in it.

The settings, the measures and the rules for calling a fix an improvement were fixed before any result, and are kept below as they were written. The commit that adds them comes before the one that adds the results.

## What came out
140 seasons, none with a plan stopped by the solver's time limit; the main policy's 20 on seeds 0 to 19 are identical to those saved in `runs/replay/`. All 140 were run twice on 23 December 2026, in Claude's workspace and then on my computer, with the same results; the saved ones are from my computer. The supplement's section S8 has the tables.

- **Every stricter rule released fewer areas with mines, and declared fewer zones free.** The main policy released 1.40 a season and declared 12.6 zones free. Three sources gave 0.80 and 10.3; ten years, 0.90 and 11.0; a second visit, 0.45 and 10.6; all three together, 0.15 and 8.1. Mine areas cleared did not change. By the rule below, all but ten years (*p* = .07) count as improvements.
- **The strictest held on the new seeds:** 0.15 a season against 1.60, with 8.6 zones free against 13.1. No setting reached the design's target of none.
- **Mine areas that nobody flagged still left with their zones,** about one a season under every setting.
- **The forecast can be corrected, mostly by giving fewer dates.** Read at the 98.5th percentile of its draws instead of the 90th, the first forecast had 20 of 22 zones free by their week (91%), and 21 of 22 (95%) on the new seeds; but 1.1 zones a season got a date, against 3.3. Adding weeks took 17 of them, and left almost no zone with a date.
- **The mid-season forecast's miss did not repeat:** 27 of 37 zones were free by their P90 week on seeds 0 to 19 (73%), and 33 of 38 on the new seeds (87%), with no correction.

The gain from a second visit is a best case. In the simulated field each visit is a fresh draw, so what the first misses the second usually finds; in the field, the people who did not know the first time may still not know.

**Three notes, added after a fresh read on the evening of 23 December:**

- The 28 areas behind the 1.40 were cancelled on reports of safe use, 25 of them at the first visit. "After visits that found nothing", below, fits 27: one, ECV-0118, had a second-hand report of an accident at its first visit, which the second visit's reports explained away.
- A visit that finds nothing hears the same kinds of report in the simulated field whether or not the area holds mines. So a third source or ten years of safe use helps here only because fewer visits meet it, which sends a team back; the replay cannot say what either is worth in the field.
- The surer percentile's dates go nearly all to two zones: ECV-Z16 and ECV-Z19 hold 21 of the 22 on seeds 0 to 19 and 20 of the 22 on the new seeds. The correction is tested on new seasons, not on new zones, and the exact intervals, which take the dates as independent, are too narrow.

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

It runs the seasons that are not saved yet in `runs/experiments/`, in worker processes (`N_JOBS`, as for the replay; 2 keeps the planner clear of its two-minute limit, which 8 at once can hit), and writes the tables there. It calls no language model and needs no key. As in the replay, a saved season is used again only if the code, the rules, the models, the data and the versions of Python and the libraries are the same; a stopped run resumes. `python experiments/summarise.py` makes the tables again from the saved seasons, and `python experiments/test_two_fixes.py` runs the tests.
