import json

from origin_0.libero_plus import HZ, VIEWS


def main():
    identity = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    camera = {
        "color": [[[128, 128, 128] for _ in range(16)] for _ in range(16)],
        "intrinsic_matrix": [[16, 0, 8], [0, 16, 8], [0, 0, 1]],
        "extrinsics_matrix": identity,
    }
    print(json.dumps({
        "instruction": "turn on the stove",
        "additional_info": {"step_index": 0, "frequency": HZ},
        "state": {"world_from_base": identity, "ee_pose": [0.5, 0, 0.4, 1, 0, 0, 0],
                  "arm_joint_state": [0] * 7, "ee_joint_state": [1]},
        "vision": {name: camera for name in VIEWS},
    }))


if __name__ == "__main__":
    main()
