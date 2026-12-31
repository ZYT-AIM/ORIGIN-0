"""Release invariants for the published RoboTwin and co-trained policies."""
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import yaml

from origin_0 import checkpoint, conditioning, download
from origin_0.asset_layout import COTRAIN, COTRAIN_ROBODOJO, DEFAULT, LIBERO_PLUS, ROBODOJO, WEIGHTS, inference_dir


class Variants(unittest.TestCase):
    def test_published_manifest(self):
        robotwin = dict(download.entries(download.HERE / "assets.sha256", "robotwin"))
        pretrain = dict(download.entries(download.HERE / "assets.sha256", "pretrain"))
        self.assertEqual(len(robotwin), 9)
        self.assertEqual(len(pretrain), 5)
        self.assertEqual(sum(key.startswith("shared/pretrained/stats/") for key in pretrain), 2)
        self.assertEqual(sum(key.startswith("shared/umt5/") for key in robotwin), 2)
        self.assertEqual(WEIGHTS, {
            DEFAULT: "robotwin/inference/Robotwin_posttrain.pt",
            COTRAIN: "shared/pretrained/Cotrain_pretrain.pt",
            COTRAIN_ROBODOJO: "shared/pretrained/Cotrain_pretrain.pt",
            ROBODOJO: "robodojo/inference/Robodojo_posttrain.pt",
            LIBERO_PLUS: "Libero-plus/inference/post-trained-ckpt/step_040000.pt",
        })
        self.assertEqual(inference_dir(LIBERO_PLUS), "Libero-plus/inference")
        manifest = download.HERE / "assets.sha256"
        self.assertEqual(dict(download.entries(manifest, LIBERO_PLUS)), {
            **dict(download.entries(manifest, "umt5")),
            WEIGHTS[LIBERO_PLUS]: checkpoint.DIGESTS[LIBERO_PLUS],
            "Libero-plus/inference/stats/eef.json": conditioning.LIBERO_PLUS_STATS_SHA256,
        })
        self.assertEqual(checkpoint.CONTRACTS[LIBERO_PLUS], checkpoint.CONTRACT)
        for variant, name in ((DEFAULT, WEIGHTS[DEFAULT]), (COTRAIN, WEIGHTS[COTRAIN]),
                              (COTRAIN_ROBODOJO, WEIGHTS[COTRAIN_ROBODOJO])):
            entries = robotwin if variant == DEFAULT else pretrain
            self.assertEqual(entries[name], checkpoint.DIGESTS[variant])
        self.assertEqual(checkpoint.CONTRACTS[COTRAIN_ROBODOJO], checkpoint.COTRAIN_CONTRACT)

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
            for variant, name in ((DEFAULT, WEIGHTS[DEFAULT]), (COTRAIN, WEIGHTS[COTRAIN]),
                                  (COTRAIN_ROBODOJO, WEIGHTS[COTRAIN_ROBODOJO])):
                (Path(tmp) / name).parent.mkdir(parents=True, exist_ok=True)
                (Path(tmp) / name).write_bytes(b"wrong checkpoint")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    checkpoint.load_policy(tmp, "cpu", variant)
            with self.assertRaisesRegex(ValueError, "variant"):
                checkpoint.load_policy(tmp, "cpu", "unknown")
            with self.assertRaisesRegex(ValueError, "variant"):
                checkpoint.load_policy(tmp, "cpu", ROBODOJO)
            name = Path(tmp) / WEIGHTS[LIBERO_PLUS]
            name.parent.mkdir(parents=True)
            name.write_bytes(b"wrong checkpoint")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                checkpoint.load_libero_plus(tmp, "cpu")
            load.assert_not_called()

    def test_libero_plus_checkpoint(self):
        model = torch.nn.ModuleDict({name: torch.nn.Linear(1, 1, dtype=torch.bfloat16)
                                     for name in checkpoint.MODULES})
        weights = {name: module.state_dict() for name, module in model.items()}
        weights.update(latent_state_predictor={}, inverse_latent_action_encoder={},
                       torch_dtype="torch.bfloat16", model_contract=checkpoint.CONTRACT,
                       action_decoder_type="flow_matching", step=40000)
        with (patch.object(checkpoint, "checked_file", return_value=weights) as read,
              patch.object(checkpoint, "ORIGIN_0", return_value=model) as build):
            for step in (40000.0, 39999, True):
                with self.subTest(step=step), self.assertRaisesRegex(ValueError, "metadata"):
                    weights["step"] = step
                    checkpoint.load_libero_plus("assets", "cpu")
            build.assert_not_called()
            weights["step"] = 40000
            self.assertIs(checkpoint.load_libero_plus("assets", "cpu"), model)
            read.assert_called_with(Path("assets") / WEIGHTS[LIBERO_PLUS], checkpoint.DIGESTS[LIBERO_PLUS])
            build.assert_called_once_with(LIBERO_PLUS)
            self.assertFalse(model.training)
            self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))

    def test_libero_plus_stats(self):
        fields = {"target_key": "eef", "q01": [0] * 10, "q99": [1] * 10}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "eef.json"
            data = json.dumps(fields).encode()
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                conditioning.read_libero_plus_stats(tmp)
            with patch.object(conditioning, "LIBERO_PLUS_STATS_SHA256", hashlib.sha256(data).hexdigest()):
                low, high = conditioning.read_libero_plus_stats(tmp)
                for vector, expected in ((low, 0), (high, 1)):
                    self.assertEqual(vector.dtype, np.float32)
                    np.testing.assert_array_equal(vector, np.full(10, expected))
            for update in ({"extra": 0}, {"target_key": "base"}, {"q01": [0] * 9},
                           {"q01": [0] * 9 + [True]}, {"q01": [float("nan")] * 10},
                           {"q99": [0] * 10}, {"q99": [-1] * 10}):
                with self.subTest(update=update):
                    data = json.dumps(fields | update).encode()
                    path.write_bytes(data)
                    with (patch.object(conditioning, "LIBERO_PLUS_STATS_SHA256", hashlib.sha256(data).hexdigest()),
                          self.assertRaises(ValueError)):
                        conditioning.read_libero_plus_stats(tmp)

    def test_libero_plus_download_sources(self):
        manifest = download.HERE / "assets.sha256"
        keys = [key for key, _ in download.entries(manifest, LIBERO_PLUS)] + [WEIGHTS[DEFAULT]]
        base = "https://huggingface.co/ZYT-AI/ORIGIN-0/resolve/main"
        urls = [
            f"{base}/{WEIGHTS[LIBERO_PLUS]}",
            f"{base}/Libero-plus/inference/stats/eef.json",
            f"{download.ORIGIN_ASSETS}/{WEIGHTS[DEFAULT]}",
            *(f"{download.WAN_UMT5}/{key.removeprefix(download.UMT5_PREFIX)}"
              for key, _ in download.entries(manifest, "umt5")),
        ]
        data = b"sample"
        files = [(key, hashlib.sha256(data).hexdigest()) for key in keys]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mirror = root / "mirror"
            for key in keys:
                path = mirror / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
            with (patch.dict("os.environ", clear=True),
                  patch.object(download, "urlopen", side_effect=lambda url, timeout: io.BytesIO(data)) as get):
                self.assertEqual(download.prepare(root / "default", files), len(keys) * len(data))
                self.assertCountEqual([call.args[0] for call in get.call_args_list], urls)
                get.reset_mock()
                self.assertEqual(download.prepare(root / "mirrored", files, source=str(mirror), offline=True),
                                 len(keys) * len(data))
                get.assert_not_called()
