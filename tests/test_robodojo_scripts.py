"""Exercise the RoboDojo launchers from outside the checkout, without a GPU."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get("ORIGIN_0_ASSETS") or ROOT / "assets")


class RoboDojoLaunch(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bench = Path(tmp.name) / "RoboDojo test"
        self.tasks = [row.split()[0] for row in
                      (ROOT / "scripts/robodojo/tasks.txt").read_text().splitlines()
                      if row.strip() and not row.startswith("#")]
        self.policy = self.bench / "XPolicyLab/policy/ORIGIN_0/eval.sh"
        self.policy.parent.mkdir(parents=True)
        self.policy.write_text("#!/usr/bin/env bash\nexit 0\n")
        scripts = self.bench / "scripts"
        internal = scripts / "internal"
        internal.mkdir(parents=True)
        (internal / "task_inventory.py").write_text(
            "import sys\n"
            "print('\\n'.join(%r))\n" % self.tasks
        )
        (scripts / "robodojo.sh").write_text("""#!/usr/bin/env bash
set -eu
printf '%s\\n' "$@"
""")
        self.env = dict(PATH=str(Path(sys.executable).parent) + os.pathsep + os.environ["PATH"],
                        ROBODOJO_ROOT=str(self.bench), ORIGIN_0_ASSETS=str(ASSETS),
                        GPU_LIST="2,5", POLICY_ENV="policy", SIM_ENV="sim")

    def launch(self, *args, script="robodojo/eval.sh", **env):
        return subprocess.run(["bash", ROOT / "scripts" / script, *args], cwd=self.bench,
                              text=True, capture_output=True, env={**self.env, **env})

    def test_full(self):
        result = self.launch("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        blocks = result.stdout.strip().split("benchmark\n")
        self.assertEqual(len(blocks), 4)
        self.assertEqual(blocks[0], "")
        for seed, body in enumerate(blocks[1:]):
            args = ["benchmark", *body.strip().splitlines()]
            self.assertEqual(args[args.index("--ckpt") + 1], "robodojo")
            self.assertEqual(args[args.index("--seed") + 1], str(seed))
            self.assertEqual(args[args.index("--eval-num") + 1], "native")
            self.assertEqual(args[args.index("--gpu-ids") + 1], "2,5")
            self.assertEqual(args[args.index("--action-type") + 1], "ee")
            self.assertEqual(args[args.index("--env-cfg") + 1], "arx_x5")
            self.assertEqual(args[args.index("--run-id") + 1], f"origin0-robodojo-seed{seed}")
            self.assertTrue(args[args.index("--tasks-file") + 1].endswith("scripts/robodojo/tasks.txt"))
            self.assertIn("--dry-run", args)
            self.assertEqual(args[args.index("--policy-dir") + 1],
                             str(self.bench / "XPolicyLab/policy/ORIGIN_0"))

    def test_reject_robotwin_variant(self):
        for variant in ("robotwin_clean", "cotrain_pretrain_robotwin", "bad"):
            result = self.launch("--dry-run", ORIGIN_0_VARIANT=variant)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)

    def test_pretrain_variant_requires_pretrained_assets(self):
        result = self.launch("--dry-run", ORIGIN_0_VARIANT="cotrain_pretrain_robodojo")
        needed = [
            ASSETS / "shared/pretrained/Cotrain_pretrain.pt",
            ASSETS / "shared/pretrained/stats/eef/left.json",
            ASSETS / "shared/pretrained/stats/eef/right.json",
        ]
        if all(path.is_file() for path in needed):
            self.assertEqual(result.returncode, 0, result.stderr)
            blocks = result.stdout.strip().split("benchmark\n")
            args = ["benchmark", *blocks[1].strip().splitlines()]
            self.assertEqual(args[args.index("--ckpt") + 1], "cotrain_pretrain_robodojo")
            self.assertEqual(args[args.index("--run-id") + 1],
                             "origin0-cotrain_pretrain_robodojo-seed0")
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)

    def test_reject_before_launch(self):
        for overrides in (dict(GPU_LIST=""), dict(GPU_LIST="1,1"), dict(GPU_LIST="0-7"),
                          dict(POLICY_ENV=""), dict(SIM_ENV="")):
            result = self.launch("--dry-run", **overrides)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
        (self.bench / "scripts/internal/task_inventory.py").write_text(
            "print('stack_bowls')\n")
        result = self.launch("--dry-run")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)

    def test_single_task_uses_native_eval_num(self):
        result = self.launch("stack_bowls", "1", "2", "5", "policy", "sim",
                             script="robodojo/eval_task.sh")
        self.assertEqual(result.returncode, 0, result.stderr)
        args = result.stdout.splitlines()
        self.assertEqual(args[0], "eval")
        self.assertEqual(args[args.index("--task") + 1], "stack_bowls")
        self.assertEqual(args[args.index("--ckpt") + 1], "robodojo")
        self.assertEqual(args[args.index("--seed") + 1], "1")
        pretrain = self.launch("stack_bowls", "1", "2", "5", "policy", "sim",
                               script="robodojo/eval_task.sh",
                               ORIGIN_0_VARIANT="cotrain_pretrain_robodojo")
        if (ASSETS / "shared/pretrained/Cotrain_pretrain.pt").is_file():
            self.assertEqual(pretrain.returncode, 0, pretrain.stderr)
            self.assertEqual(pretrain.stdout.splitlines()[
                pretrain.stdout.splitlines().index("--ckpt") + 1], "cotrain_pretrain_robodojo")
        else:
            self.assertNotEqual(pretrain.returncode, 0)
        self.assertEqual(args[args.index("--eval-num") + 1], "native")
        self.assertEqual(args[args.index("--policy-gpu") + 1], "2")
        self.assertEqual(args[args.index("--env-gpu") + 1], "5")

    def test_missing_checkpoint_is_rejected(self):
        empty = Path(self.bench) / "empty-assets"
        empty.mkdir()
        result = self.launch("--dry-run", ORIGIN_0_ASSETS=str(empty))
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(result.stdout)


class RoboDojoCatalog(unittest.TestCase):
    def test_catalog_covers_the_official_runnable_tasks(self):
        tasks = [row.split()[0] for row in
                 (ROOT / "scripts/robodojo/tasks.txt").read_text().splitlines()
                 if row.strip() and not row.startswith("#")]
        self.assertEqual(len(tasks), 54)
        self.assertEqual(len(set(tasks)), 54)
        self.assertEqual(sum(name.endswith("_random") for name in tasks), 12)
        self.assertIn("stack_bowls", tasks)
        self.assertIn("stack_bowls_random", tasks)
