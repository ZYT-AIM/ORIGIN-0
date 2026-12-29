"""WebSocket policy boundary for dual-arm Aloha-AgileX EEF control."""

from copy import copy
import os
from pathlib import Path

import numpy as np
import torch

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.action_chunks import validate_action_chunk
from XPolicyLab.utils.process_data import get_action_dim, get_robot_action_dim_info

from origin_0.audit import start_audit
from origin_0.checkpoint import load_policy
from origin_0.asset_layout import DEFAULT, WEIGHTS
from origin_0.conditioning import read_stats
from origin_0.online import AuditedText, OnlineText
from origin_0.geometry import verified_mount
from origin_0.runtime import Episode, HZ, HORIZON

POLICY_DIR = Path(__file__).resolve().parent


def _asset(value):
    p = Path(value).expanduser()
    if p.parts[:1] == ("assets",) and os.getenv("ORIGIN_0_ASSETS"):
        return Path(os.environ["ORIGIN_0_ASSETS"]).expanduser().resolve().joinpath(*p.parts[1:])
    return p if p.is_absolute() else POLICY_DIR / p


def _index(value):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError("Invalid environment index")
    return int(value)


class Model(ModelTemplate):
    _audit = None

    def __init__(self, model_cfg):
        self.model_cfg = dict(model_cfg)
        self.action_type = model_cfg["action_type"]
        env = model_cfg["env_cfg_type"]
        if (env != "aloha_agilex" or self.action_type != "ee"
                or model_cfg.get("bench_name") != "RoboTwin"
                or model_cfg.get("control_hz") != HZ or model_cfg.get("replan_steps") != HORIZON):
            raise ValueError("Expected RoboTwin aloha_agilex / ee at 15 Hz with 15 actions")
        self.robot_action_dim_info = get_robot_action_dim_info(env)
        self.action_dim = get_action_dim(env, self.action_type)
        if (self.action_dim != 16 or self.robot_action_dim_info["arm_dim"] != [6, 6]
                or self.robot_action_dim_info["ee_dim"] != [1, 1]):
            raise ValueError("Incompatible Aloha-AgileX action schema")
        self.device = torch.device(model_cfg["device"])
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Unsupported device")
        if self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA device required")
        directory = model_cfg.get("embodiment_dir")
        self.mount = verified_mount(_asset(directory)) if directory else None
        stats = read_stats(_asset(model_cfg["stats_dir"]))
        self.endpoints = np.stack([stats["eef/left"], stats["eef/right"]], axis=1)
        self.variant = model_cfg.get("variant", DEFAULT)
        if model_cfg.get("checkpoint_path") or model_cfg.get("bundle_dir"):
            raise ValueError("Use the published variant instead of an external checkpoint")
        if model_cfg.get("ckpt_name") not in (None, self.variant):
            raise ValueError("Checkpoint label disagrees with the inference variant")
        self.policy = load_policy(_asset(model_cfg["assets_dir"]), self.device, self.variant)
        print(f"Loaded {self.variant} from {WEIGHTS[self.variant]}", flush=True)
        self.cache = OnlineText(_asset(model_cfg["umt5_root"]), self.device)
        self.reset()
        self._audit = start_audit(self)
        if self._audit is not None:
            self.cache = AuditedText(self.cache, self._audit)

    def prepare_case(self, case_meta=None):
        if self._audit is not None:
            self._audit.record("prepare_case", case_meta)
        return {"policy": "ORIGIN_0", "variant": self.variant, "action_type": "ee",
                "control_hz": HZ, "replan_steps": HORIZON}

    def on_trial_end(self, result=None):
        if self._audit is not None:
            self._audit.record("trial_end", result)
        return super().on_trial_end(result)

    def reset(self):
        self.episodes = {}
        self.order = []
        if self._audit is not None:
            self._audit.record("reset", self.episodes, self.order)

    def update_obs(self, obs):
        if self._audit is None:
            return self.update_obs_batch([obs])
        self._update_obs_batch([obs], batch=False)

    def update_obs_batch(self, obs_list):
        self._update_obs_batch(obs_list, batch=True)

    def _update_obs_batch(self, obs_list, batch):
        indices = [_index(o["env_idx"] if len(obs_list) > 1 else o.get("env_idx", 0))
                   for o in obs_list]
        if not indices or len(set(indices)) != len(indices):
            raise ValueError("Expected unique environment IDs")
        # Commit a batch only after every environment passes validation.
        pending = {}
        for i, obs in zip(indices, obs_list):
            episode = copy(self.episodes[i]) if i in self.episodes else Episode(self.mount)
            episode.frames = episode.frames.copy()
            episode.observe(obs)
            pending[i] = episode
        self.episodes.update(pending)
        self.order = indices
        if self._audit is not None:
            self._audit.record("observation", obs_list, indices, self.episodes, batch)

    def get_action(self):
        if self._audit is None:
            return self.get_action_batch(self.order[:1])[0]
        return self._get_action_batch(self.order[:1])[0]

    def get_action_batch(self, env_idx_list=None):
        if self._audit is not None:
            self._audit.record("unsupported_batch")
        return self._get_action_batch(env_idx_list)

    def _get_action_batch(self, env_idx_list):
        requested = self.order if env_idx_list is None else env_idx_list
        if isinstance(requested, (int, np.integer)):
            requested = [requested]
        ids = [_index(i) for i in requested]
        if not ids or len(set(ids)) != len(ids) or any(i not in self.episodes for i in ids):
            raise ValueError("Missing or duplicate environment observations")
        result = []
        pending = {i: copy(self.episodes[i]) for i in ids}
        for episode in pending.values():
            chunk = episode.predict(self.policy, self.cache, self.endpoints, self.device)
            validate_action_chunk(chunk, self)
            result.append(chunk)
        self.episodes.update(pending)
        return result
