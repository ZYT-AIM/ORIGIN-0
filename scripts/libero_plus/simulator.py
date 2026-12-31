import hashlib
import os
import re
from contextlib import closing, contextmanager
from pathlib import Path
from urllib.parse import urlparse

import numpy as np


_SIM_SEED = 7
_SETTLE_STEPS = 30
_RESOLUTION = 256
_STEP_LIMITS = {"libero_spatial": 400, "libero_object": 400, "libero_goal": 400}
_CAMERAS = {
    "cam_head": ("agentview_image", "agentview"),
    "cam_wrist": ("robot0_eye_in_hand_image", "robot0_eye_in_hand"),
}
_PERTURBATION = re.compile(
    r"(?:_view_.*|_language_.*|_noise_\d+$|_table_\d+$|_tb_\d+$|"
    r"_light_\d+$|_add_\d+$|_moved_level\d+_sample\d+$|_level\d+_sample\d+$|_initstate_\d+$)"
)


def _instruction(task):
    if "_language_" in task.name:
        text = task.language
        if isinstance(text, (list, tuple)):
            text = " ".join(str(part) for part in text)
        return str(text or "").strip().lower()
    name = _PERTURBATION.sub("", task.name)
    if name and name[0].isupper() and "SCENE" in name:
        name = name[name.find("SCENE") + (8 if "SCENE10" in name else 7):]
    return " ".join(part for part in name.split("_") if part)


def _case_seed(suite, task_id, base_seed):
    key = f"libero-plus:E40k:paired-v1:{suite}:{task_id}:0:{_SIM_SEED}"
    if base_seed != 0:
        key += f":base-seed:{base_seed}"
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:4], "big")


@contextmanager
def _direct_connection(url):
    hosts = (urlparse(url).hostname, "localhost", "127.0.0.1")
    previous = {key: os.environ.get(key) for key in ("NO_PROXY", "no_proxy")}
    try:
        for key, old in previous.items():
            entries = [part for part in (old or "").split(",") if part]
            for host in hosts:
                if host and host not in entries:
                    entries.insert(0, host)
            os.environ[key] = ",".join(entries)
        yield
    finally:
        for key, old in previous.items():
            if old is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old


@contextmanager
def _simulator_imports():
    missing_float = not hasattr(np, "float_")
    if missing_float:
        np.float_ = np.float64
    try:
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv, env_wrapper

        blur = getattr(env_wrapper, "motion_blur", None)
        if np.__version__.startswith("1.") or blur is None:
            yield benchmark, get_libero_path, OffScreenRenderEnv
            return
        fromstring = np.fromstring

        def read_array(string, dtype=float, count=-1, sep=""):
            if sep == "":
                return np.frombuffer(string, dtype=dtype, count=count)
            return fromstring(string, dtype=dtype, count=count, sep=sep)

        def motion_blur(image, severity=1):
            np.fromstring = read_array
            try:
                return blur(image, severity=severity)
            finally:
                np.fromstring = fromstring

        env_wrapper.motion_blur = motion_blur
        try:
            yield benchmark, get_libero_path, OffScreenRenderEnv
        finally:
            env_wrapper.motion_blur = blur
    finally:
        if missing_float:
            del np.float_


def _observation(env, raw, instruction, frequency, step_index):
    from robosuite.utils.camera_utils import get_camera_extrinsic_matrix, get_camera_intrinsic_matrix

    vision = {}
    for key, (image_key, camera) in _CAMERAS.items():
        image = np.ascontiguousarray(raw[image_key][::-1, :])
        height, width = image.shape[:2]
        vision[key] = {
            "color": image,
            "shape": np.array([height, width], dtype=np.int64),
            "intrinsic_matrix": np.asarray(
                get_camera_intrinsic_matrix(env.sim, camera, height, width), dtype=np.float32
            ),
            "extrinsics_matrix": np.asarray(get_camera_extrinsic_matrix(env.sim, camera), dtype=np.float64),
        }
    sim = env.sim
    base_id = sim.model.body_name2id(env.robots[0].robot_model.root_body)
    base = np.eye(4, dtype=np.float64)
    base[:3, 3] = sim.data.body_xpos[base_id]
    base[:3, :3] = sim.data.body_xmat[base_id].reshape(3, 3)
    fingers = np.asarray(raw["robot0_gripper_qpos"], dtype=np.float32)
    opening = float(np.clip((fingers[0] - fingers[1]) / 0.08, 0.0, 1.0))
    position = np.asarray(raw["robot0_eef_pos"], dtype=np.float64)
    quaternion = np.asarray(raw["robot0_eef_quat"], dtype=np.float64)
    return {
        "data_format_version": "v1.0",
        "instruction": instruction,
        "vision": vision,
        "state": {
            "ee_pose": np.concatenate([position, quaternion[[3, 0, 1, 2]]]),
            "ee_joint_state": np.array([opening], dtype=np.float64),
            "arm_joint_state": np.asarray(raw["robot0_joint_pos"], dtype=np.float64),
            "world_from_base": base,
        },
        "additional_info": {"frequency": frequency, "step_index": step_index},
    }


def _limits(env):
    controller = env.robots[0].controller
    defaults = {
        "input_min": -1.0, "input_max": 1.0,
        "output_min": [-0.05] * 3 + [-0.5] * 3,
        "output_max": [0.05] * 3 + [0.5] * 3,
    }
    return {
        key: np.broadcast_to(np.asarray(getattr(controller, key, default), dtype=np.float64), (6,)).copy()
        for key, default in defaults.items()
    }


def _rotation(quaternion):
    q = np.asarray(quaternion, dtype=np.float64).copy()
    q /= max(float(np.linalg.norm(q)), 1e-12)
    x, y, z, w = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def _rotation_vector(rotation):
    skew = np.array([
        rotation[2, 1] - rotation[1, 2], rotation[0, 2] - rotation[2, 0], rotation[1, 0] - rotation[0, 1],
    ], dtype=np.float64)
    angle = float(np.arccos(np.clip((np.trace(rotation) - 1.0) * 0.5, -1.0, 1.0)))
    if angle < 1e-7:
        return skew * 0.5
    if np.pi - angle < 1e-5:
        axis = np.sqrt(np.maximum((np.diag(rotation) + 1.0) * 0.5, 0.0))
        axis = np.copysign(axis, skew)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        return axis * angle
    return skew / (2.0 * np.sin(angle)) * angle


def _quaternion_vector(quaternion):
    if quaternion[0] < 0:
        quaternion = -quaternion
    vector = quaternion[1:]
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return np.zeros(3, dtype=np.float64)
    angle = 2.0 * float(np.arctan2(norm, quaternion[0]))
    return vector * (angle / norm)


class _OscCommand:
    def __init__(self, limits):
        self.input_min, self.input_max = limits["input_min"], limits["input_max"]
        output_min, output_max = limits["output_min"], limits["output_max"]
        self.input_bias = 0.5 * (self.input_max + self.input_min)
        self.output_bias = 0.5 * (output_max + output_min)
        self.scale = (output_max - output_min) / np.maximum(self.input_max - self.input_min, 1e-12)

    def __call__(self, action, raw):
        absolute, delta = "ee_pose" in action, "delta_ee_pose" in action
        if absolute == delta:
            raise ValueError(f"Expected exactly one EEF pose, got keys {sorted(action)}")
        if "ee_joint_state" not in action:
            raise ValueError("Expected an ee_joint_state gripper opening fraction")
        opening = np.asarray(action["ee_joint_state"], dtype=np.float64).reshape(-1)
        if opening.size != 1:
            raise ValueError(f"Expected one gripper value, got {opening.shape}")
        if absolute:
            pose = np.asarray(action["ee_pose"], dtype=np.float64).reshape(7)
            target = _rotation(pose[[4, 5, 6, 3]])
            current = _rotation(raw["robot0_eef_quat"])
            position_delta = pose[:3] - np.asarray(raw["robot0_eef_pos"], dtype=np.float64)
            rotation_delta = _rotation_vector(target @ current.T)
        else:
            pose = np.asarray(action["delta_ee_pose"], dtype=np.float64).reshape(7)
            position_delta = pose[:3]
            rotation_delta = _quaternion_vector(pose[3:])
        metric = np.concatenate([position_delta, rotation_delta])
        command = (metric - self.output_bias) / self.scale + self.input_bias
        if absolute:
            command = np.clip(command, self.input_min, self.input_max)
        result = np.empty(7, dtype=np.float32)
        result[:6] = command
        result[6] = 1.0 - 2.0 * float(opening[0])
        return result


def _episode(env, state, client, meta):
    env.seed(_SIM_SEED)
    frequency = int(getattr(env, "control_freq", getattr(env.env, "control_freq", 20)))
    limits = _limits(env)
    command = _OscCommand(limits)
    env.reset()
    env.set_init_state(state)
    for _ in range(_SETTLE_STEPS):
        raw, _, done, _ = env.step([0, 0, 0, 0, 0, 0, -1])
        if done:
            return True, 0

    instruction = meta["instruction"]
    limit = meta["max_steps"]
    client.call("prepare_case", obs=dict(meta, controller=limits, control_freq=frequency))
    client.call("reset")
    steps = 0
    success = False
    while not success and steps < limit:
        obs = _observation(env, raw, instruction, frequency, _SETTLE_STEPS + steps)
        client.call("update_obs", obs=obs)
        actions = client.call("get_action")
        if actions is None or len(actions) == 0:
            raise RuntimeError("Policy returned an empty action chunk")
        for index, action in enumerate(actions):
            raw, _, done, _ = env.step(command(action, raw))
            steps += 1
            success = bool(done)
            if success or steps >= limit or index + 1 == len(actions):
                break
            obs = _observation(env, raw, instruction, frequency, _SETTLE_STEPS + steps)
            client.call("update_obs", obs=obs)
    client.call("trial_end", obs={
        "suite": meta["suite"], "task_id": meta["task_id"], "episode_idx": 0,
        "success": success, "task_steps": steps,
    })
    return success, steps


def evaluate(cases, url, *, policy_seed, run_id, on_result):
    from client_server.ws import WsModelClient

    if type(policy_seed) is not int or not 0 <= policy_seed < 2**32:
        raise ValueError("Expected an unsigned 32-bit base policy seed")
    with _direct_connection(url), _simulator_imports() as (benchmark, get_path, render_env), closing(
        WsModelClient(
            url=url, evaluation_id=run_id, trial_id=f"{run_id}-worker0", action_case_id="libero",
            request_timeout_s=1200, ws_ping_interval_s=None, ws_ping_timeout_s=None,
        )
    ) as client:
        factories = benchmark.get_benchmark_dict()
        suites = {}
        bddl_root = Path(get_path("bddl_files"))
        for case in cases:
            suite, task_id = case["suite"], int(case["task_id"])
            if suite not in suites:
                suites[suite] = factories[suite]()
            tasks = suites[suite]
            task = tasks.get_task(task_id)
            if task.name != case["task_name"]:
                raise ValueError(f"Task name mismatch for {suite}:{task_id}: {task.name!r}")
            seed = _case_seed(suite, task_id, policy_seed)
            meta = {
                "suite": suite, "task_id": task_id, "episode_idx": 0, "seed": _SIM_SEED,
                "instruction": _instruction(task), "task_name": task.name, "libero_plus": True,
                "max_steps": _STEP_LIMITS.get(suite, 700), "policy_seed": seed,
            }
            state = tasks.get_task_init_states(task_id)[0]
            bddl = bddl_root / task.problem_folder / task.bddl_file
            with closing(render_env(
                bddl_file_name=bddl, camera_heights=_RESOLUTION, camera_widths=_RESOLUTION, controller="OSC_POSE",
            )) as env:
                success, steps = _episode(env, state, client, meta)
            on_result({
                "suite": suite, "task_id": task_id, "task_name": task.name, "category": case["category"],
                "success": success, "steps": steps, "policy_seed": seed,
            })
