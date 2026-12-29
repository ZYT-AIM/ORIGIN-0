"""Release invariants for the two RoboTwin policies."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from origin_0 import checkpoint, download
from origin_0.asset_layout import DEFAULT, COTRAIN, WEIGHTS


class Variants(unittest.TestCase):
    def test_published_manifest(self):
        entries = dict(download.entries(download.HERE / "assets.sha256", "online"))
        self.assertEqual(len(entries), 10)
        self.assertEqual(sum(key.startswith("shared/umt5/") for key in entries), 2)
        self.assertEqual(WEIGHTS, {
            DEFAULT: "robotwin/inference/Robotwin_posttrain.pt",
            COTRAIN: "shared/pretrained/Cotrain_pretrain.pt",
        })
        for variant, name in WEIGHTS.items():
            self.assertEqual(entries[name], checkpoint.DIGESTS[variant])

    def test_architectures(self):
        for variant, targets, views in [(DEFAULT, 9, 4), (COTRAIN, 11, 6)]:
            config = yaml.safe_load((download.HERE / "configs" / f"{variant}.yaml").read_text())
            self.assertEqual(config.keys(), checkpoint.MODULES.keys())
            self.assertEqual(config["action_decoder"]["num_target_embeddings"], targets)
            encoder = config["observation_encoder"]
            self.assertEqual(encoder["num_view_embeddings"], views)
            self.assertEqual(encoder["proprio_encoder_config"]["num_encoder_pose_target_embeddings"], targets)

    def test_reject_bad_weights_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp, patch("torch.load") as load:
            for variant, name in WEIGHTS.items():
                (Path(tmp) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / name).write_bytes(b"wrong checkpoint")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    checkpoint.load_policy(tmp, "cpu", variant)
            with self.assertRaisesRegex(ValueError, "variant"):
                checkpoint.load_policy(tmp, "cpu", "unknown")
            load.assert_not_called()
