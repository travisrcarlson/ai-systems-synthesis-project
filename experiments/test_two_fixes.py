"""Tests for the two fixes (two_fixes.py, summarise.py). From the repository's root:

    python experiments/test_two_fixes.py

About 4 minutes on one processor: four of the tests run whole seasons.
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import summarise as sm                                       # noqa: E402
import two_fixes as tf                                       # noqa: E402
from twin import evaluate, factors, rules                    # noqa: E402
from twin.config import Criteria                             # noqa: E402
from twin.core import EvidenceItem                           # noqa: E402

SAVED = evaluate.ROOT / "runs" / "replay"


def saved_season(seed):
    return json.loads((SAVED / f"main_policy__none__seed{seed:02d}.json").read_text(encoding="utf-8"))


def safe_use(item_id, visit, person, years):
    item = EvidenceItem(item_id, f"{person} has used the land for {years} years.", person, f"Visit {visit}",
                        visit=visit, week=visit, years=years, source_id=person)
    return item, {"class": "absence", "reliability": 4, "template": "safe use", "visit": visit}


def dossier(*entries):
    return [item for item, _ in entries], {item.item_id: key for item, key in entries}


class SettingsTest(unittest.TestCase):
    def test_settings_are_the_design_s(self):
        self.assertEqual({k: (s.sources, s.min_years, s.min_visits) for k, s in tf.SETTINGS.items()},
                         {"main policy": (2, 5, 1), "three sources": (3, 5, 1), "ten years": (2, 10, 1),
                          "second visit": (2, 5, 2), "all three": (3, 10, 2)})


class CancelRuleTest(unittest.TestCase):
    first = dossier(safe_use("E1", 1, "a farmer", 12), safe_use("E2", 1, "a teacher", 9))
    both = dossier(safe_use("E1", 1, "a farmer", 12), safe_use("E2", 1, "a teacher", 9),
                   safe_use("E3", 2, "a herder", 6))

    def decide(self, entries):
        items, key = entries
        return rules.reference_decision(items, key, Criteria())[0]

    def test_coded_rules_cancel_at_the_first_visit(self):
        self.assertEqual(self.decide(self.first), "CANCEL")

    def test_second_visit_turns_a_first_visit_cancellation_into_another_visit(self):
        with tf.cancel_rule(2):
            self.assertEqual(self.decide(self.first), "FURTHER_NTS")

    def test_second_visit_allows_cancellation_after_the_second(self):
        with tf.cancel_rule(2):
            self.assertEqual(self.decide(self.both), "CANCEL")

    def test_second_visit_leaves_clearance_alone(self):
        seen = (EvidenceItem("E1", "The team saw a marked item.", "Survey team", "Visit 1", visit=1, week=1,
                             source_id="survey team"),
                {"class": "direct", "reliability": 1, "template": "item seen", "visit": 1})
        with tf.cancel_rule(2):
            self.assertEqual(self.decide(dossier(seen)), "CLEARANCE")

    def test_the_planner_s_factors_use_the_same_rule(self):
        with tf.cancel_rule(2):
            self.assertIs(factors.reference_decision, rules.reference_decision)

    def test_rule_is_restored_even_after_an_error(self):
        before = rules.reference_decision, factors.reference_decision
        with self.assertRaises(ZeroDivisionError):
            with tf.cancel_rule(2):
                1 / 0
        self.assertEqual((rules.reference_decision, factors.reference_decision), before)


class SeasonTest(unittest.TestCase):
    def assert_same_season(self, record, seed):
        saved = saved_season(seed)
        for part in ("metrics", "weekly", "forecasts"):
            self.assertEqual(record[part], saved[part], part)

    def test_main_policy_matches_the_saved_season_also_after_a_stricter_one(self):
        tf.run_case("second visit", 0)
        record = tf.run_case("main policy", 0)
        self.assert_same_season(record, 0)

    def test_recorded_draws_reproduce_the_forecast(self):
        record = tf.run_case("main policy", 0)
        saved = saved_season(0)["forecasts"]
        for i, week in enumerate(evaluate.FORECAST_WEEKS):
            zones = record["zones"][str(week)]
            self.assertEqual(len(zones), saved[i]["zones forecast"])
            self.assertTrue(all(sum(n for _, n in z["draws"]) == 200 for z in zones))
            for level, name in ((90, "P90"), (50, "P50")):
                dated = [z for z in zones if tf.percentile_week(z["draws"], level) is not None]
                free = [z for z in dated if z["free"] is not None and z["free"] <= tf.percentile_week(z["draws"], level)]
                self.assertEqual(len(dated), saved[i][f"zones with a {name} week"])
                self.assertEqual(len(free), saved[i][f"of those, free by their {name} week"])

    def test_two_processes_give_the_same_seasons_as_one(self):
        cases = [("second visit", 0), ("main policy", 0)]
        with tempfile.TemporaryDirectory() as one, tempfile.TemporaryDirectory() as two:
            a = tf.run_all(cases, n_jobs=1, out_dir=one, verbose=False)
            b = tf.run_all(cases, n_jobs=2, out_dir=two, verbose=False)
        self.assertEqual(a, b)


class RecordTest(unittest.TestCase):
    def test_a_record_from_the_same_method_is_read_back_and_another_is_run_again(self):
        ran = []

        def fake(name, seed, out_dir=None, method=None):
            ran.append((name, seed))
            record = {"policy": name, "seed": seed, "method": method}
            tf.save(record, out_dir)
            return record

        with tempfile.TemporaryDirectory() as folder:
            tf.save({"policy": "main policy", "seed": 1, "method": tf.method()}, folder)
            tf.save({"policy": "main policy", "seed": 2, "method": "another method"}, folder)
            original, tf.run_case = tf.run_case, fake
            try:
                tf.run_all([("main policy", 1), ("main policy", 2)], n_jobs=1, out_dir=folder, verbose=False)
            finally:
                tf.run_case = original
        self.assertEqual(ran, [("main policy", 2)])


def zone(p90, free, later_draws=0):
    """A zone whose draws are complete by week `p90` in 90% of 200, by `p90 + later_draws` in the rest."""
    draws = [[p90, 180], [p90 + later_draws, 20]] if later_draws else [[p90, 200]]
    return {"zone": "Z", "draws": draws, "free": free}


def season(name, seed, zones=(), **metrics):
    base = {m: 0 for m in sm.MEASURES}
    base.update({"released with mines (critical)": 0, **metrics})
    return {"policy": name, "seed": seed, "metrics": base, "zones": {"1": list(zones), "27": []}}


class PercentileTest(unittest.TestCase):
    def test_no_interpolation_and_none_after_the_season(self):
        draws = [[10, 180], [20, 19], [None, 1]]
        self.assertEqual([tf.percentile_week(draws, p) for p in (90, 90.5, 99.5, 100)], [10, 20, 20, None])


class CoverageTest(unittest.TestCase):
    zones = [zone(10, 10), zone(10, 14), zone(50, None), zone(20, 25)]

    def test_a_zone_never_free_counts_as_not_free(self):
        self.assertEqual(sm.coverage(self.zones), (1, 4))

    def test_a_later_week_counts_and_one_after_week_52_loses_its_date(self):
        self.assertEqual(sm.coverage(self.zones, later=5), (3, 3))

    def test_a_surer_percentile_moves_the_week(self):
        self.assertEqual(sm.coverage([zone(10, 14, later_draws=5)]), (0, 1))
        self.assertEqual(sm.coverage([zone(10, 14, later_draws=5)], level=100), (1, 1))

    def test_the_main_policy_s_coverage_is_table_s7_s(self):
        records = [tf.run_case("main policy", 0)]
        self.assertEqual(sm.coverage(records[0]["zones"]["1"]),
                         (saved_season(0)["forecasts"][0]["of those, free by their P90 week"],
                          saved_season(0)["forecasts"][0]["zones with a P90 week"]))


class FitTest(unittest.TestCase):
    def test_later_is_the_smallest_shift_that_reaches_90_percent(self):
        zones = [zone(10, 10)] * 8 + [zone(10, 13), zone(10, 17)]
        self.assertEqual(sm.fit_later(zones), 3)

    def test_later_is_zero_where_the_forecast_already_holds(self):
        self.assertEqual(sm.fit_later([zone(10, 9)] * 9 + [zone(10, None)]), 0)

    def test_surer_is_the_lowest_half_step_that_reaches_90_percent(self):
        zones = [{"zone": "Z", "draws": [[10, 185], [12, 15]], "free": 11}] * 10
        self.assertEqual(sm.fit_surer(zones), 93.0)          # 186 of 200 draws, the first step past week 10

    def test_leave_one_out_fits_on_the_other_seasons_only(self):
        records = [season("main policy", s, [zone(10, 10)] * 9 + [zone(10, 12)]) for s in range(3)]
        records.append(season("main policy", 3, [zone(10, 16)] * 10))
        rows = sm.leave_one_out(records, 1, sm.fit_later)
        self.assertEqual([r["seed"] for r in rows], [0, 1, 2, 3])
        self.assertEqual(rows[3]["fitted"], 0)               # the three others hold without a correction
        self.assertEqual((rows[3]["free"], rows[3]["dated"]), (0, 10))
        self.assertGreater(rows[0]["fitted"], 0)


class StatisticsTest(unittest.TestCase):
    def test_the_sign_test_leaves_out_ties(self):
        self.assertAlmostEqual(sm.sign_test(0, 7), 2 / 2 ** 7)
        self.assertEqual(sm.sign_test(0, 0), 1.0)

    def test_the_exact_interval_is_table_s7_s(self):
        self.assertEqual([round(100 * x) for x in sm.exact_interval(47, 66)], [59, 82])

    def test_the_paired_table_compares_seed_by_seed(self):
        name = "released with mines (critical)"
        records = [season("main policy", s, **{name: v}) for s, v in enumerate((2, 1, 1, 0))]
        records += [season("three sources", s, **{name: v}) for s, v in enumerate((1, 1, 0, 0))]
        row = sm.paired_table(records, "main policy").set_index("measure").loc[name]
        self.assertEqual((row["difference"], row["higher"], row["same"], row["lower"]), (-0.5, 0, 2, 2))
        self.assertAlmostEqual(row["p"], 0.5)


class ChoiceTest(unittest.TestCase):
    def pick(self, results):
        name, free = "released with mines (critical)", "zones declared free"
        return sm.choose([season(s, seed, **{name: r[seed], free: z}) for s, (r, z) in results.items()
                          for seed in range(10)])

    def test_the_fewest_releases_with_mines(self):
        self.assertEqual(self.pick({"main policy": ([1] * 10, 12), "three sources": ([0] * 5 + [1] * 5, 11),
                                    "all three": ([0] * 10, 5)}), "all three")

    def test_within_a_tenth_the_one_with_more_zones_free(self):
        self.assertEqual(self.pick({"main policy": ([1] * 10, 12), "second visit": ([0] * 9 + [1], 11),
                                    "all three": ([0] * 10, 5)}), "second visit")

    def test_the_main_policy_is_not_a_choice(self):
        self.assertEqual(self.pick({"main policy": ([0] * 10, 12), "three sources": ([1] * 10, 11)}), "three sources")


if __name__ == "__main__":
    unittest.main(verbosity=2)
