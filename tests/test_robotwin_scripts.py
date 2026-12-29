"""Exercise the RoboTwin launchers from outside the checkout, without a GPU."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import yaml


ROOT = Path(__file__).resolve().parents[1]


class RoboTwinLaunch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bench = Path(tmp.name) / "RoboTwin test"
        self.tasks = [row.split()[0] for row in
                      (ROOT / "scripts/robotwin/tasks.txt").read_text().splitlines()
                      if row.strip() and not row.startswith("#")]
        self.config = self.bench / "env_cfg/eval/all_tasks.yml"
        self.config.parent.mkdir(parents=True)
        self.config.write_text(yaml.safe_dump(dict(tasks=self.tasks, gpu_ids="0-7")))
        self.policy = self.bench / "XPolicyLab/policy/ORIGIN_0/eval.sh"
        self.policy.parent.mkdir(parents=True)
        self.policy.write_text('printf "%s\\n" "$@"\ncat "$ROBOTWIN_EVAL_ARGS_FILE"\n')
        scripts = self.bench / "scripts"
        scripts.mkdir()
        (scripts / "eval_policy_xpolicylab.py").touch()
        (scripts / "eval_policy.sh").write_text("""set -eu
python - "$@" <<'PYTHON'
import json, sys, yaml
args = sys.argv[1:]
with open(args[args.index("--config") + 1]) as f:
    print(json.dumps([args, yaml.safe_load(f)]))
PYTHON
exit "${FAKE_EXIT:-0}"
""")
        self.env = dict(PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
                        ROBOTWIN_ROOT=str(self.bench), ORIGIN_0_ASSETS=str(self.bench),
                        GPU_LIST="2,5", POLICY_ENV="policy", SIM_ENV="sim")

    def launch(self, *args, script="robotwin/eval.sh", **env):
        return subprocess.run(["bash", ROOT / "scripts" / script, *args], cwd=self.bench,
                              text=True, capture_output=True, env={**self.env, **env})

    def test_full(self):
        result = self.launch("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        clean, random = map(json.loads, result.stdout.splitlines())
        for (args, cfg), domain, language in ((clean, "demo_clean", "seen"),
                                              (random, "demo_randomized", "unseen")):
            self.assertEqual(cfg, dict(tasks=self.tasks, gpu_ids=[2, 5], jobs_per_gpu=1,
                                       num_workers=1, enable_remote=False))
            self.assertEqual(args[0], "multitask")
            for key, value in (("--task-config", domain), ("--instruction-type", language),
                               ("--test-num", "100"), ("--seed", "0"), ("--frequency", "15")):
                self.assertEqual(args[args.index(key) + 1], value)
            self.assertIn("--expert-check", args)
            self.assertIn("--dry-run", args)
            self.assertNotIn("--eval-batch", args)
            self.assertFalse(Path(args[args.index("--config") + 1]).exists())
        self.assertEqual(yaml.safe_load(self.config.read_text())["gpu_ids"], "0-7")

    def test_reject_before_launch(self):
        for overrides in (dict(GPU_LIST=""), dict(GPU_LIST="1,1"), dict(GPU_LIST="0-7"),
                          dict(ORIGIN_0_AUDIT_DIR="/tmp"), dict(ORIGIN_0_BUNDLE="candidate"),
                          dict(ORIGIN_0_VARIANT="bad")):
            result = self.launch("--dry-run", **overrides)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
        for bad in (self.tasks[:-1], self.tasks[:-1] + [self.tasks[0]], self.tasks[:-1] + ["other"]):
            self.config.write_text(yaml.safe_dump(dict(tasks=bad)))
            result = self.launch("--dry-run")
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)

    def test_stop_after_failed_domain(self):
        result = self.launch(FAKE_EXIT="17")
        self.assertEqual(result.returncode, 17)
        self.assertIn("demo_clean", result.stdout)
        self.assertNotIn("demo_randomized", result.stdout)
        self.assertNotIn("--dry-run", result.stdout)

    def test_both_variants(self):
        args = ("adjust_bottle", "demo_randomized", "1", "2", "5", "policy", "sim")
        for variant in ("robotwin_clean", "cotrain_pretrain_robotwin"):
            env = {"ORIGIN_0_VARIANT": variant}
            single = self.launch(*args, script="robotwin/eval_task.sh", **env)
            self.assertEqual(single.returncode, 0, single.stderr)
            self.assertEqual(single.stdout.splitlines()[2], variant)
            self.assertIn("--instruction_type\nunseen\n--test_num\n1\n", single.stdout)
            full = self.launch("--dry-run", **env)
            self.assertEqual(full.returncode, 0, full.stderr)
            self.assertEqual(len(full.stdout.splitlines()), 2)
            for flags, _ in map(json.loads, full.stdout.splitlines()):
                self.assertEqual(flags[flags.index("--ckpt-name") + 1], variant)
