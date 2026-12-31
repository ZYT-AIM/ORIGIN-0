"""CPU checks for RoboDojo inference assets, cache-only text and runtime."""

import hashlib
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import yaml

from origin_0 import download
from origin_0.asset_layout import COTRAIN, COTRAIN_ROBODOJO, PRETRAIN_STATS, ROBODOJO, WEIGHTS
from origin_0.cache import MissingEmbedding, TextCache
from origin_0.checkpoint import DIGESTS, load_policy, load_robodojo
from origin_0.conditioning import (pretrain_robotwin_endpoints, read_pretrain_eef,
                                   read_pretrain_robodojo_stats, read_quantile_stats,
                                   robodojo_dim_mask, text_key)
from origin_0.inference import Policy
from origin_0.geometry import load_x5_embodiment, x5_camera_poses, x5_link_poses, x5_scaled_intrinsics
from origin_0.runtime import RobodojoEpisode, robodojo_frame_from_obs

ROOT = Path(__file__).resolve().parents[1]
ASSETS = Path(os.environ.get("ORIGIN_0_ASSETS") or ROOT / "assets")
RELEASE = ASSETS / "robodojo" / "inference"


def robodojo_observation(instruction="Stack the three bowls together."):
    state = {}
    for i, side in enumerate(("left", "right")):
        state[f"{side}_ee_pose"] = np.array(
            [0.3, 0.2 - i * 0.4, 0.9, 1.0, 0, 0, 0], np.float32)
        state[f"{side}_ee_joint_state"] = np.array([0.5], np.float32)
        state[f"{side}_arm_joint_state"] = np.zeros(6, np.float32)
    vision = {
        name: {"color": np.zeros((480, 640, 3), np.uint8)}
        for name in ("cam_head", "cam_left_wrist", "cam_right_wrist")
    }
    return dict(state=state, vision=vision, instruction=instruction)


class ManifestTest(unittest.TestCase):
    def test_robodojo_group_lists_300_files_including_meshes_and_umt5(self):
        files = dict(download.entries(download.HERE / "assets.sha256", "robodojo"))
        self.assertEqual(len(files), 300)
        self.assertEqual(files[WEIGHTS[ROBODOJO]], DIGESTS[ROBODOJO])
        self.assertIn("robodojo/inference/embodiment/config.yml", files)
        self.assertIn("robodojo/inference/embodiment/urdf/X5A.urdf", files)
        self.assertEqual(sum(key.startswith("robodojo/inference/embodiment/urdf/meshes/")
                             for key in files), 11)
        self.assertEqual(sum(key.startswith("robodojo/inference/text_embeds/")
                             for key in files), 280)
        self.assertEqual(sum(key.startswith("robodojo/inference/stats/") for key in files), 4)

    def test_source_keys_accept_upload_tree_and_inference_dir(self):
        key = "robodojo/inference/Robodojo_posttrain.pt"
        self.assertEqual(download.source_keys(key), [key, "Robodojo_posttrain.pt"])

    def test_download_groups_include_runtime_dependencies(self):
        self.assertEqual(len(download.entries(download.HERE / "assets.sha256", "robotwin")), 9)
        self.assertEqual(len(download.entries(download.HERE / "assets.sha256", "pretrain")), 5)
        self.assertEqual(len(download.entries(download.HERE / "assets.sha256", "robodojo")), 300)
        self.assertEqual(len(download.entries(download.HERE / "assets.sha256", "umt5")), 2)


class DownloadTest(unittest.TestCase):
    def test_local_upload_tree_installs_meshes(self):
        files = dict(download.entries(download.HERE / "assets.sha256", "robodojo"))
        sample = [
            "robodojo/inference/embodiment/config.yml",
            "robodojo/inference/embodiment/urdf/X5A.urdf",
            "robodojo/inference/embodiment/urdf/meshes/base_link.STL",
            "robodojo/inference/stats/eef/left.json",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            mirror = Path(tmp) / "mirror"
            dest = Path(tmp) / "assets"
            for key in sample:
                src = ASSETS / key
                self.assertTrue(src.is_file(), key)
                path = mirror / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(src.read_bytes())
            download.prepare(dest, [(key, files[key]) for key in sample],
                             source=str(mirror), offline=True)
            for key in sample:
                self.assertEqual((dest / key).read_bytes(), (ASSETS / key).read_bytes())

    def test_inference_dir_relative_source(self):
        files = dict(download.entries(download.HERE / "assets.sha256", "robodojo"))
        key = "robodojo/inference/embodiment/urdf/meshes/link1.STL"
        with tempfile.TemporaryDirectory() as tmp:
            mirror = Path(tmp) / "inference"
            dest = Path(tmp) / "assets"
            src = ASSETS / key
            path = mirror / "embodiment/urdf/meshes/link1.STL"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(src.read_bytes())
            download.prepare(dest, [(key, files[key])], source=str(mirror), offline=True)
            self.assertEqual((dest / key).read_bytes(), src.read_bytes())


class CacheOnlyTest(unittest.TestCase):
    def test_missing_embedding_does_not_fall_back_to_remote_encoder(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = TextCache([tmp])
            with self.assertRaises(MissingEmbedding):
                cache.read("Move the block")

    def test_packaged_cache_reads_known_instruction(self):
        cache = TextCache([RELEASE / "text_embeds"])
        key = text_key("Stack the three bowls together.")
        self.assertTrue((RELEASE / "text_embeds" / key).is_file())
        self.assertTrue(cache.has("Stack the three bowls together."))
        context, mask = cache.read("Stack the three bowls together.")
        self.assertEqual(tuple(context.shape), (128, 4096))
        self.assertEqual(tuple(mask.shape), (128,))


class GeometryRuntimeTest(unittest.TestCase):
    def test_deploy_yml_is_cache_only(self):
        cfg = yaml.safe_load((ROOT / "policy/ORIGIN_0/deploy_robodojo.yml").read_text())
        self.assertEqual(cfg["bench_name"], "RoboDojo")
        self.assertEqual(cfg["env_cfg_type"], "arx_x5")
        self.assertEqual(cfg["action_type"], "ee")
        self.assertEqual(cfg["variant"], "robodojo")
        self.assertEqual(cfg["control_hz"], 25)
        self.assertEqual(cfg["replan_steps"], 25)
        self.assertEqual(cfg["text_mode"], "cache")
        self.assertEqual(cfg["assets_dir"], "assets")
        self.assertEqual(cfg["stats_dir"], "assets/robodojo/inference/stats")
        self.assertEqual(cfg["embodiment_dir"], "assets/robodojo/inference/embodiment")
        self.assertEqual(cfg["text_cache_dirs"], ["assets/robodojo/inference/text_embeds"])
        self.assertNotIn("umt5_root", cfg)
        self.assertNotIn("checkpoint_path", cfg)

    def test_architecture_matches_robotwin_clean(self):
        robo = yaml.safe_load((download.HERE / "configs/robodojo.yaml").read_text())
        twin = yaml.safe_load((download.HERE / "configs/robotwin_clean.yaml").read_text())
        self.assertEqual(set(robo), set(twin))

    def test_x5_embodiment_and_runtime_shapes(self):
        calib = load_x5_embodiment(RELEASE / "embodiment")
        obs = robodojo_observation()
        links = x5_link_poses(obs["state"], calib)
        self.assertEqual(x5_camera_poses(links, calib).shape, (3, 4, 4))
        self.assertEqual(x5_scaled_intrinsics((336, 448), calib).shape, (3, 3, 3))
        frame = robodojo_frame_from_obs(obs, calib)
        self.assertEqual(tuple(frame.video.shape), (3, 3, 336, 448))
        low, high = read_quantile_stats(RELEASE / "stats")
        self.assertEqual(low.shape, (5, 10))
        self.assertEqual(robodojo_dim_mask().sum(axis=1).tolist(), [10, 10, 6, 6, 0])
        pre_low, pre_high = read_pretrain_robodojo_stats(ASSETS / PRETRAIN_STATS)
        np.testing.assert_array_equal(pre_low[:2], low[:2])
        np.testing.assert_array_equal(pre_high[:2], high[:2])
        self.assertTrue((pre_low[2:] == 0).all() and (pre_high[2:] == 0).all())

        class Stub(torch.nn.Module):
            def forward(self, **kwargs):
                out = torch.zeros(1, 1, 25, 5, 10)
                out[:, :, :, :2, 3] = 1
                out[:, :, :, :2, 7] = 1
                return out

        class Cache:
            def read(self, instruction):
                return torch.zeros(128, 4096, dtype=torch.bfloat16), torch.ones(128, dtype=torch.bool)

        episode = RobodojoEpisode(calib)
        episode.observe(obs)
        actions = episode.predict(Stub(), Cache(), low, high, torch.device("cpu"))
        self.assertEqual(actions.shape, (25, 16))
        self.assertTrue(np.isfinite(actions).all())

    def test_pretrained_stats_match_published_eef_quantiles(self):
        stats = read_pretrain_eef(ASSETS / PRETRAIN_STATS)
        endpoints = pretrain_robotwin_endpoints(ASSETS / PRETRAIN_STATS)
        self.assertEqual(endpoints.shape, (2, 2, 10))
        np.testing.assert_array_equal(endpoints[0, 0], stats["eef/left"][0])
        np.testing.assert_array_equal(endpoints[1, 1], stats["eef/right"][1])
        packed_low, packed_high = read_quantile_stats(RELEASE / "stats")
        np.testing.assert_array_equal(packed_low[0], stats["eef/left"][0])
        np.testing.assert_array_equal(packed_high[1], stats["eef/right"][1])

    def test_cross_benchmark_variants_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "RoboDojo"):
            Policy.from_pretrained(ASSETS, benchmark=ROBODOJO, variant=COTRAIN)
        with self.assertRaisesRegex(ValueError, "RoboTwin"):
            Policy.from_pretrained(ASSETS, benchmark="robotwin", variant=COTRAIN_ROBODOJO)
        with self.assertRaisesRegex(ValueError, "RoboTwin"):
            Policy.from_pretrained(ASSETS, benchmark="robotwin", variant=ROBODOJO)

    def test_load_cotrain_robodojo_rejects_wrong_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / WEIGHTS[COTRAIN_ROBODOJO]
            path.parent.mkdir(parents=True)
            path.write_bytes(b"not the pinned weights")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_policy(tmp, "cpu", COTRAIN_ROBODOJO)

    def test_load_robodojo_rejects_wrong_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / WEIGHTS[ROBODOJO]
            path.parent.mkdir(parents=True)
            path.write_bytes(b"not the pinned weights")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_robodojo(tmp, "cpu")

    def test_installed_manifest_matches_files(self):
        files = download.entries(download.HERE / "assets.sha256", "robodojo")
        for key, expected in files:
            path = ASSETS / key
            self.assertTrue(path.is_file(), key)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            self.assertEqual(digest, expected, key)


if __name__ == "__main__":
    unittest.main()
