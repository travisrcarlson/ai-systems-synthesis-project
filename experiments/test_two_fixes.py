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


if __name__ == "__main__":
    unittest.main(verbosity=2)
