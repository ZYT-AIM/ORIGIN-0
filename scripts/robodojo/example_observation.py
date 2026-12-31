"""Print one synthetic RoboDojo input for an offline CLI check."""

import json

import numpy as np


def observation():
    state = {}
    for i, side in enumerate(("left", "right")):
        state[f"{side}_ee_pose"] = [0.3, 0.2 - i * 0.4, 0.9, 1.0, 0.0, 0.0, 0.0]
        state[f"{side}_arm_joint_state"] = [0.0] * 6
        state[f"{side}_ee_joint_state"] = [0.5]
    rgb = np.zeros((480, 640, 3), dtype=np.uint8)
    rgb[:, :, 1] = 255
    vision = {name: {"color": rgb.tolist()} for name in
              ("cam_head", "cam_left_wrist", "cam_right_wrist")}
    return {
        "instruction": "Stack the three bowls together.",
        "state": state,
        "vision": vision,
        "env_idx": 0,
    }


if __name__ == "__main__":
    print(json.dumps(observation()))
