import ast
from collections import Counter
import json
from pathlib import Path


SUITE_COUNTS = {
    "libero_spatial": 2402,
    "libero_object": 2518,
    "libero_goal": 2591,
    "libero_10": 2519,
}
CATEGORY_COUNTS = {
    "Background Textures": 1076,
    "Robot Initial States": 1550,
    "Camera Viewpoints": 1599,
    "Language Instructions": 1537,
    "Light Conditions": 1142,
    "Sensor Noise": 1601,
    "Objects Layout": 1525,
}


def _unique_dict(pairs):
    entries = {}
    for key, value in pairs:
        if not isinstance(key, str) or key in entries:
            raise ValueError(f"invalid or duplicate metadata key: {key!r}")
        entries[key] = value
    return entries


def _read_task_map(path):
    module = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    assignments = [
        node.value for node in module.body
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "libero_task_map"
            for target in node.targets
        )
    ]
    if len(assignments) != 1 or not isinstance(assignments[0], ast.Dict):
        raise ValueError("expected one literal libero_task_map dictionary")
    mapping = assignments[0]
    return _unique_dict(zip(map(ast.literal_eval, mapping.keys),
                            map(ast.literal_eval, mapping.values)))


def load_catalog(libero_root):
    benchmark = Path(libero_root) / "libero/libero/benchmark"
    task_map = _read_task_map(benchmark / "libero_suite_task_map.py")
    classification = json.loads(
        (benchmark / "task_classification.json").read_text(encoding="utf-8"),
        object_pairs_hook=_unique_dict,
    )
    suites = set(SUITE_COUNTS)
    if set(task_map) - {"libero_90"} != suites:
        raise ValueError("unexpected or missing suites in task map")
    if not isinstance(classification, dict) or set(classification) != suites:
        raise ValueError("unexpected or missing suites in task classification")

    catalog = []
    for suite, count in SUITE_COUNTS.items():
        names = task_map[suite]
        if (not isinstance(names, list) or len(names) != count
                or any(not isinstance(name, str) or not name for name in names)
                or len(set(names)) != count):
            raise ValueError(f"{suite}: expected {count} unique task names")
        rows = classification[suite]
        if not isinstance(rows, list):
            raise ValueError(f"{suite}: expected a list of classifications")
        categories = {}
        for row in rows:
            if (not isinstance(row, dict) or not isinstance(row.get("name"), str)
                    or not isinstance(row.get("category"), str)
                    or row["category"] not in CATEGORY_COUNTS):
                raise ValueError(f"{suite}: invalid classification: {row!r}")
            name = row["name"]
            if name in categories:
                raise ValueError(f"{suite}: duplicate classification for {name!r}")
            categories[name] = row["category"]
        if categories.keys() != set(names):
            missing = sorted(set(names) - categories.keys())
            unexpected = sorted(categories.keys() - set(names))
            raise ValueError(f"{suite}: classification names differ from task map "
                             f"(missing: {missing[:3]}, unexpected: {unexpected[:3]})")
        catalog.extend(dict(suite=suite, task_id=i, task_name=name, category=categories[name])
                       for i, name in enumerate(names))
    counts = dict(Counter(row["category"] for row in catalog))
    if counts != CATEGORY_COUNTS:
        raise ValueError(f"unexpected category counts: {counts}")
    return catalog


def _task_key(row):
    if not isinstance(row, dict):
        raise ValueError("expected a task record object")
    suite, task_id = row.get("suite"), row.get("task_id")
    if not isinstance(suite, str) or type(task_id) is not int:
        raise ValueError("expected a string suite and an integer task_id")
    return suite, task_id


def _stats(successes, trials, expected_trials):
    return dict(successes=successes, trials=trials, expected_trials=expected_trials,
                success_rate=successes / trials if trials else None)


def summarize(catalog, results, *, complete):
    expected = {}
    names = set()
    expected_suites, expected_categories = Counter(), Counter()
    for row in catalog:
        key = _task_key(row)
        suite, task_id = key
        name, category = row.get("task_name"), row.get("category")
        if (suite not in SUITE_COUNTS or not 0 <= task_id < SUITE_COUNTS[suite]
                or not isinstance(name, str) or not name
                or not isinstance(category, str) or category not in CATEGORY_COUNTS):
            raise ValueError(f"invalid catalog task: {key!r}")
        if key in expected or (suite, name) in names:
            raise ValueError(f"duplicate catalog task: {key!r} ({name!r})")
        expected[key] = name, category
        names.add((suite, name))
        expected_suites[suite] += 1
        expected_categories[category] += 1
    if complete and (expected_suites != SUITE_COUNTS or expected_categories != CATEGORY_COUNTS):
        raise ValueError("complete scoring requires the full LIBERO-Plus catalog")

    seen = set()
    suite_trials, suite_successes = Counter(), Counter()
    category_trials, category_successes = Counter(), Counter()
    for row in results:
        key = _task_key(row)
        if key not in expected:
            raise ValueError(f"unexpected result: {key!r}")
        if key in seen:
            raise ValueError(f"duplicate result: {key!r}")
        name, category = expected[key]
        if row.get("task_name") != name or row.get("category") != category:
            raise ValueError(f"task name or category mismatch for {key!r}")
        success, steps, seed = row.get("success"), row.get("steps"), row.get("policy_seed")
        if type(success) is not bool or type(steps) is not int or steps < 0 or type(seed) is not int:
            raise ValueError(f"invalid success, steps, or policy_seed for {key!r}")
        seen.add(key)
        suite = key[0]
        suite_trials[suite] += 1
        suite_successes[suite] += success
        category_trials[category] += 1
        category_successes[category] += success
    if complete and len(seen) != len(expected):
        missing = sorted(expected.keys() - seen)
        raise ValueError(f"missing {len(missing)} result(s), including {missing[:3]}")

    categories = {k: _stats(category_successes[k], category_trials[k], expected_categories[k])
                  for k in CATEGORY_COUNTS}
    summary = {
        "complete": bool(complete),
        "overall": _stats(sum(suite_successes.values()), len(seen), len(expected)),
        "suites": {k: _stats(suite_successes[k], suite_trials[k], expected_suites[k])
                   for k in SUITE_COUNTS},
        "categories": categories,
    }
    if complete:
        summary["category_macro_success_rate"] = (
            sum(row["success_rate"] for row in categories.values()) / len(CATEGORY_COUNTS)
        )
    return summary
