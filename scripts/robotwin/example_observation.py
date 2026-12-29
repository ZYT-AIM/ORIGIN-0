"""Print one synthetic 15 Hz input for an offline CLI check."""

import json

import numpy as np


def observation():
    state = {}
    for i, side in enumerate(("left", "right")):
        state[f"{side}_ee_pose"] = [
            0.12 + i * 0.4, 0.2, 0.9, np.cos(0.7 + i), 0, np.sin(0.7 + i), 0,
        ]
        state[f"{side}_arm_joint_state"] = (np.arange(6) * 0.1).tolist()
        state[f"{side}_ee_joint_state"] = [float(i)]
    rgb = np.zeros((240, 320, 3), dtype=np.uint8)
    rgb[:, :, 0] = 255
    return {
        "instruction": "Use the right arm to pick up the bottle with ridges on bottom in the correct orientation",
        "additional_info": {"frequency": 15, "timestep": 0},
        "state": state,
        "vision": {"cam_head": {
            "color": rgb.tolist(),
            "intrinsic_matrix": np.eye(3).tolist(),
            "extrinsics_matrix": np.eye(4)[:3].tolist(),
        }},
        "env_idx": 0,
    }


if __name__ == "__main__":
    print(json.dumps(observation()))
