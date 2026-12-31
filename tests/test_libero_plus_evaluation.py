from importlib.util import module_from_spec, spec_from_file_location
from itertools import chain, repeat
import json
from pathlib import Path
import unittest
from unittest.mock import patch


spec = spec_from_file_location(
    "libero_plus_catalog", Path(__file__).resolve().parents[1] / "scripts/libero_plus/catalog.py"
)
catalog_module = module_from_spec(spec)
spec.loader.exec_module(catalog_module)
load_catalog, summarize = catalog_module.load_catalog, catalog_module.summarize


SUITES = [("libero_spatial", 2402), ("libero_object", 2518),
          ("libero_goal", 2591), ("libero_10", 2519)]
CATEGORIES = [("Background Textures", 1076), ("Robot Initial States", 1550),
              ("Camera Viewpoints", 1599), ("Language Instructions", 1537),
              ("Light Conditions", 1142), ("Sensor Noise", 1601), ("Objects Layout", 1525)]
ROOT = Path("upstream")
BENCHMARK = ROOT / "libero/libero/benchmark"


def metadata():
    labels = chain.from_iterable(repeat(name, count) for name, count in CATEGORIES)
    task_map = {suite: [f"task_{i}" for i in range(count)]
                for suite, count in reversed(SUITES)}
    classification = {
        suite: list(reversed([dict(name=name, category=next(labels), id=i + 1)
                              for i, name in enumerate(task_map[suite])]))
        for suite, _ in SUITES
    }
    return task_map, classification


def load_fixture(task_map, classification, *, source=None, encoded=None):
    if source is None:
        source = f"raise RuntimeError('do not execute upstream code')\nlibero_task_map = {task_map!r}\n"
    files = {BENCHMARK / "libero_suite_task_map.py": source,
             BENCHMARK / "task_classification.json": json.dumps(classification) if encoded is None else encoded}
    with patch.object(Path, "read_text", autospec=True,
                      side_effect=lambda path, *, encoding: files[path]):
        return load_catalog(ROOT)


def result(task, *, success=True, **overrides):
    return {**task, "success": success, "steps": 10, "policy_seed": 17, **overrides}


class LiberoPlusCatalogTest(unittest.TestCase):
    def test_literal_inventory_order_and_name_join(self):
        task_map, classification = metadata()
        task_map["libero_90"] = ["excluded"]
        for row in classification["libero_spatial"]:
            row["id"] = 1
        catalog = load_fixture(task_map, classification)
        self.assertEqual(len(catalog), 10030)
        self.assertEqual(list(dict.fromkeys(row["suite"] for row in catalog)),
                         [suite for suite, _ in SUITES])
        self.assertEqual(catalog[0], dict(suite="libero_spatial", task_id=0,
                                         task_name="task_0", category="Background Textures"))
        self.assertEqual(catalog[1076]["category"], "Robot Initial States")
        self.assertEqual(catalog[2402]["task_id"], 0)
        self.assertEqual(catalog[-1]["task_id"], 2518)

    def test_classification_validation(self):
        for error, change in [
            ("names differ", {"name": "unclassified_task"}),
            ("duplicate classification", {"name": "task_2400"}),
            ("category counts", {"category": "Light Conditions"}),
            ("invalid classification", {"category": "Unknown"}),
        ]:
            with self.subTest(error=error):
                task_map, classification = metadata()
                classification["libero_spatial"][0].update(change)
                with self.assertRaisesRegex(ValueError, error):
                    load_fixture(task_map, classification)

    def test_invalid_metadata_files(self):
        task_map, classification = metadata()
        for source, encoded in [
            ("libero_task_map = build_map()", None),
            ("libero_task_map = {'libero_goal': [], 'libero_goal': []}", None),
            (None, '{"libero_goal": [], "libero_goal": []}'),
            (None, "[]"),
        ]:
            with self.subTest(source=source, encoded=encoded), self.assertRaises(ValueError):
                load_fixture(task_map, classification, source=source, encoded=encoded)
        task_map["libero_10"].pop()
        with self.assertRaisesRegex(ValueError, "2519 unique task names"):
            load_fixture(task_map, classification)


class LiberoPlusSummaryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.catalog = load_fixture(*metadata())
        cls.results = [
            result(task, success=(task["suite"] == "libero_spatial"))
            for task in cls.catalog
        ]

    def test_disjoint_union_is_order_independent_and_category_macro_is_unweighted(self):
        even, odd = self.results[::2], self.results[1::2]
        combined = summarize(self.catalog, chain(reversed(odd), even), complete=True)
        self.assertEqual(combined, summarize(self.catalog, self.results, complete=True))
        self.assertEqual(combined, json.loads(json.dumps(combined, allow_nan=False)))
        self.assertTrue(combined["complete"])
        self.assertEqual(combined["overall"], dict(trials=10030, expected_trials=10030,
                                                   successes=2402, success_rate=2402 / 10030))
        robot_rate = (2402 - 1076) / 1550
        self.assertEqual(combined["category_macro_success_rate"], (1 + robot_rate) / 7)
        self.assertEqual([row["trials"] for row in combined["suites"].values()],
                         [count for _, count in SUITES])
        self.assertEqual([row["trials"] for row in combined["categories"].values()],
                         [count for _, count in CATEGORIES])
        self.assertEqual([row["success_rate"] for row in combined["categories"].values()],
                         [1, robot_rate, 0, 0, 0, 0, 0])

    def test_missing_results_and_partial_score(self):
        with self.assertRaisesRegex(ValueError, "missing 1 result"):
            summarize(self.catalog, self.results[:-1], complete=True)
        with self.assertRaisesRegex(ValueError, "full LIBERO-Plus catalog"):
            summarize(self.catalog[:1], self.results[:1], complete=True)
        partial = summarize(self.catalog, iter(self.results[:1]), complete=False)
        self.assertFalse(partial["complete"])
        self.assertNotIn("category_macro_success_rate", partial)
        self.assertEqual(partial["overall"], dict(trials=1, expected_trials=10030,
                                                  successes=1, success_rate=1.0))
        self.assertIsNone(partial["categories"]["Light Conditions"]["success_rate"])
        self.assertIsNone(summarize(self.catalog, [], complete=False)["overall"]["success_rate"])

    def test_duplicate_unexpected_and_mismatched_results_are_rejected(self):
        row = self.results[0]
        for message, rows in [
            ("duplicate result", [row, dict(row, policy_seed=18)]),
            ("unexpected result", [dict(row, task_id=2402)]),
            ("unexpected result", [dict(row, suite="libero_90")]),
            ("name or category mismatch", [dict(row, task_name="different_task")]),
            ("name or category mismatch", [dict(row, category="Light Conditions")]),
            ("integer task_id", [dict(row, task_id=False)]),
            ("invalid success", [dict(row, success=1)]),
            ("invalid success", [dict(row, steps=-1)]),
            ("invalid success", [dict(row, policy_seed=True)]),
            ("invalid success", [{k: v for k, v in row.items() if k != "steps"}]),
            ("task record object", [[row]]),
        ]:
            with self.subTest(message=message, rows=rows), self.assertRaisesRegex(ValueError, message):
                summarize(self.catalog, rows, complete=False)
