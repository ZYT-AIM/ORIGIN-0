"""WebSocket policy boundary for dual-arm EEF control."""

from copy import copy
import os
from pathlib import Path

import numpy as np
import torch

from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_action_dim, get_robot_action_dim_info, unpack_robot_state

from origin_0.audit import start_audit
from origin_0.checkpoint import load_policy, load_robodojo
from origin_0.asset_layout import (COTRAIN, COTRAIN_ROBODOJO, DEFAULT, LIBERO_PLUS,
                                   PRETRAIN_STATS, ROBODOJO, WEIGHTS)
from origin_0.inference import Policy
from origin_0.libero_plus import HZ as LIBERO_HZ, HORIZON as LIBERO_HORIZON
from origin_0.cache import TextCache
from origin_0.conditioning import (pretrain_robotwin_endpoints, read_pretrain_robodojo_stats,
                                   read_quantile_stats, read_stats)
from origin_0.online import AuditedText, OnlineText
from origin_0.geometry import load_x5_embodiment, verified_mount
from origin_0.runtime import Episode, RobodojoEpisode, HZ, HORIZON, ROBODOJO_HZ, ROBODOJO_CHUNK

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
        self.bench_name = model_cfg.get("bench_name")
        if self.bench_name == "LIBERO-Plus":
            self._init_libero_plus(model_cfg, env)
            return
        if self.bench_name == "RoboDojo":
            self._init_robodojo(model_cfg, env)
            return
        if (env != "aloha_agilex" or self.action_type != "ee"
                or self.bench_name != "RoboTwin"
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
        self.variant = model_cfg.get("variant", DEFAULT)
        if self.variant not in (DEFAULT, COTRAIN):
            raise ValueError("RoboTwin requires robotwin_clean or cotrain_pretrain_robotwin")
        assets = _asset(model_cfg["assets_dir"])
        if self.variant == COTRAIN:
            self.endpoints = pretrain_robotwin_endpoints(assets / PRETRAIN_STATS)
        else:
            stats = read_stats(_asset(model_cfg["stats_dir"]))
            self.endpoints = np.stack([stats["eef/left"], stats["eef/right"]], axis=1)
        if model_cfg.get("checkpoint_path") or model_cfg.get("bundle_dir"):
            raise ValueError("Use the published variant instead of an external checkpoint")
        if model_cfg.get("ckpt_name") not in (None, self.variant):
            raise ValueError("Checkpoint label disagrees with the inference variant")
        self.policy = load_policy(assets, self.device, self.variant)
        print(f"Loaded {self.variant} from {WEIGHTS[self.variant]}", flush=True)
        self.cache = OnlineText(_asset(model_cfg["umt5_root"]), self.device)
        self.reset()
        self._audit = start_audit(self)
        if self._audit is not None:
            self.cache = AuditedText(self.cache, self._audit)

    def _init_libero_plus(self, model_cfg, env):
        if (env != "franka_libero" or self.action_type != "ee"
                or model_cfg.get("control_hz") != LIBERO_HZ
                or model_cfg.get("replan_steps") != LIBERO_HORIZON
                or model_cfg.get("eval_batch")):
            raise ValueError("Expected serial LIBERO-Plus Franka end-effector control at 20 Hz")
        if (model_cfg.get("variant", LIBERO_PLUS) != LIBERO_PLUS
                or model_cfg.get("ckpt_name") not in (None, LIBERO_PLUS)
                or model_cfg.get("checkpoint_path") or model_cfg.get("bundle_dir")):
            raise ValueError("Use the published libero_plus variant")
        assets = _asset(model_cfg["assets_dir"])
        text_root = model_cfg.get("text_cache_dir")
        self.libero = Policy.from_pretrained(assets, device=model_cfg["device"], benchmark=LIBERO_PLUS,
                                            text_cache_dir=_asset(text_root) if text_root else None)
        self.case_task = None
        self.case_instruction = None

    def _init_robodojo(self, model_cfg, env):
        if (env != "arx_x5" or self.action_type != "ee"
                or model_cfg.get("control_hz") != ROBODOJO_HZ
                or model_cfg.get("replan_steps") != ROBODOJO_CHUNK):
            raise ValueError("Expected RoboDojo arx_x5 / ee at 25 Hz with 25 actions")
        if model_cfg.get("text_mode", "cache") != "cache":
            raise ValueError("RoboDojo requires text_mode=cache")
        self.robot_action_dim_info = get_robot_action_dim_info(env)
        self.action_dim = get_action_dim(env, self.action_type)
        self.device = torch.device(model_cfg.get("device", "cuda"))
        if self.device.type not in ("cpu", "cuda"):
            raise ValueError("Unsupported device")
        if self.device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("BF16 CUDA device required")
        if model_cfg.get("checkpoint_path") or model_cfg.get("bundle_dir"):
            raise ValueError("Use the published variant instead of an external checkpoint")
        self.variant = model_cfg.get("variant", ROBODOJO)
        if self.variant not in (ROBODOJO, COTRAIN_ROBODOJO):
            raise ValueError("RoboDojo requires robodojo or cotrain_pretrain_robodojo")
        if model_cfg.get("ckpt_name") not in (None, self.variant):
            raise ValueError("Checkpoint label disagrees with the inference variant")
        assets = _asset(model_cfg["assets_dir"])
        self.calib = load_x5_embodiment(_asset(model_cfg["embodiment_dir"]))
        if self.variant == COTRAIN_ROBODOJO:
            self.low, self.high = read_pretrain_robodojo_stats(assets / PRETRAIN_STATS)
        else:
            self.low, self.high = read_quantile_stats(_asset(model_cfg["stats_dir"]))
        roots = model_cfg.get("text_cache_dirs")
        if isinstance(roots, str):
            roots = roots.split(os.pathsep)
        if not isinstance(roots, (list, tuple)) or not roots:
            raise ValueError("Expected ordered text cache directories")
        self.cache = TextCache([_asset(d) for d in roots])
        if self.variant == COTRAIN_ROBODOJO:
            self.policy = load_policy(assets, self.device, self.variant)
        else:
            self.policy = load_robodojo(assets, self.device)
        print(f"Loaded {self.variant} from {WEIGHTS[self.variant]}", flush=True)
        self.reset()
        self._audit = None

    def prepare_case(self, case_meta=None):
        if self.bench_name == "LIBERO-Plus":
            case = case_meta or {}
            task = case["suite"], case["task_id"]
            if case.get("control_freq", LIBERO_HZ) != LIBERO_HZ:
                raise ValueError("Expected LIBERO-Plus observations at 20 Hz")
            if task != self.case_task:
                self.libero.episode.new_task()
                self.case_task = task
            self.case_instruction = case.get("instruction")
            return {"policy": "ORIGIN_0", "variant": LIBERO_PLUS, "action_type": "ee",
                    "checkpoint": WEIGHTS[LIBERO_PLUS], "replan_seconds": 1.0,
                    "history_offsets": [-80, -60, -40, -20, 0], "history_capture_mode": "new",
                    "binarize_gripper": True, "time_unit": "seconds", "action_format": "pose_delta_9d"}
        if self.bench_name == "RoboDojo":
            return {"policy": "ORIGIN_0", "bench_name": "RoboDojo", "variant": self.variant,
                    "action_type": "ee", "control_hz": ROBODOJO_HZ, "replan_steps": ROBODOJO_CHUNK}
        if self._audit is not None:
            self._audit.record("prepare_case", case_meta)
        return {"policy": "ORIGIN_0", "variant": self.variant, "action_type": "ee",
                "control_hz": HZ, "replan_steps": HORIZON}

    def on_trial_end(self, result=None):
        if self._audit is not None:
            self._audit.record("trial_end", result)
        return super().on_trial_end(result)

    def reset(self):
        if self.bench_name == "LIBERO-Plus":
            self.libero.reset()
            return
        self.episodes = {}
        self.order = []
        if self._audit is not None:
            self._audit.record("reset", self.episodes, self.order)

    def update_obs(self, obs):
        if self.bench_name == "LIBERO-Plus":
            if not (obs.get("instruction") or obs.get("instructions")):
                obs = dict(obs, instruction=self.case_instruction)
            return self.libero.observe(obs)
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
        pending = {}
        for i, obs in zip(indices, obs_list):
            if i in self.episodes:
                episode = copy(self.episodes[i])
            elif self.bench_name == "RoboDojo":
                episode = RobodojoEpisode(self.calib)
            else:
                episode = Episode(self.mount)
            episode.frames = list(episode.frames) if self.bench_name == "RoboDojo" else episode.frames.copy()
            episode.observe(obs)
            pending[i] = episode
        self.episodes.update(pending)
        self.order = indices
        if self._audit is not None:
            self._audit.record("observation", obs_list, indices, self.episodes, batch)

    def get_action(self):
        if self.bench_name == "LIBERO-Plus":
            return self.libero.predict()
        if self._audit is None:
            return self.get_action_batch(self.order[:1])[0]
        return self._get_action_batch(self.order[:1])[0]

    def get_action_batch(self, env_idx_list=None):
        if self._audit is not None:
            self._audit.record("unsupported_batch")
        return self._get_action_batch(env_idx_list)

    def _get_action_batch(self, env_idx_list):
        from XPolicyLab.utils.action_chunks import validate_action_chunk

        requested = self.order if env_idx_list is None else env_idx_list
        if isinstance(requested, (int, np.integer)):
            requested = [requested]
        ids = [_index(i) for i in requested]
        if not ids or len(set(ids)) != len(ids) or any(i not in self.episodes for i in ids):
            raise ValueError("Missing or duplicate environment observations")
        result = []
        pending = {i: copy(self.episodes[i]) for i in ids}
        for episode in pending.values():
            if self.bench_name == "RoboDojo":
                episode.frames = list(episode.frames)
                packed = episode.predict(self.policy, self.cache, self.low, self.high, self.device)
                if len(packed) != ROBODOJO_CHUNK:
                    raise ValueError("Decoded RoboDojo action chunk length does not match replan_steps")
                chunk = unpack_robot_state(packed, "ee", self.robot_action_dim_info)
            else:
                chunk = episode.predict(self.policy, self.cache, self.endpoints, self.device)
            validate_action_chunk(chunk, self)
            result.append(chunk)
        self.episodes.update(pending)
        return result
