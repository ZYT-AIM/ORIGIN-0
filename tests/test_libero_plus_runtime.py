from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from origin_0.libero_plus import LiberoPlusEpisode, decode, inputs


LOW = np.full(10, -1, dtype=np.float32)
HIGH = np.ones(10, dtype=np.float32)
TEXT = (torch.arange(12, dtype=torch.bfloat16).reshape(3, 4), torch.tensor([True, False, True]))


def observation(step, head=1.0):
    world = np.eye(4)
    world[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    world[:3, 3] = [1, 2, 3]
    pixels = np.arange(285, dtype=np.uint8).reshape(5, 19, 3)

    def camera(x, rgb):
        extrinsics = np.eye(4)
        extrinsics[0, 3] = x
        return dict(color=rgb, intrinsic_matrix=[[10, 0, 9], [0, 12, 2], [0, 0, 1]],
                    extrinsics_matrix=world @ extrinsics)

    return dict(
        additional_info=dict(step_index=step, frequency=20), instruction=["Pick up the bowl"],
        vision=dict(cam_head=camera(head, pixels), cam_wrist=camera(step / 20, pixels[::-1])),
        state=dict(ee_pose=[1, 3, 3, 1, 0, 0, 0], ee_joint_state=[0.625],
                   arm_joint_state=np.arange(7) + 0.125, world_from_base=world),
    )


def prediction():
    z = torch.zeros(1, 1, 20, 5, 10)
    z[0, 0, :, 0, 3] = 1
    z[0, 0, :, 0, 7] = 1
    z[0, 0, :, 0, 9] = 1
    return z


def test_capture_grid_native_tensors_and_calibration():
    episode = LiberoPlusEpisode()
    cache = SimpleNamespace(read=lambda instruction: TEXT if instruction == "Pick up the bowl" else None)
    batches = []

    def model(**batch):
        batches.append(batch)
        return prediction()

    obs = observation(30)
    episode.observe(obs)
    assert not episode.frames
    actions = episode.predict(model, cache, LOW, HIGH, "cpu")
    assert len(actions) == 20 and list(batches[-1]["video_timestamps"][0]) == [0]
    for step in range(31, 131):
        episode.observe(observation(step, head=17.0))
    episode.predict(model, cache, LOW, HIGH, "cpu")
    assert [f.step for f in episode.frames] == [50, 70, 90, 110, 130]
    assert episode.step == 130
    batch = batches[-1]
    first_image = torch.from_numpy(obs["vision"]["cam_head"]["color"]).permute(2, 0, 1).float()
    resized = F.interpolate(first_image[None], (256, 256), mode="bilinear", align_corners=False, antialias=True)
    assert batch["video"].shape == (1, 5, 2, 3, 256, 256)
    assert batch["video"].dtype == torch.bfloat16
    assert torch.equal(batch["video"][0, 0, 0], (resized[0] * (2 / 255) - 1).bfloat16())
    assert batch["camera_valid"].all() and batch["view_valid"].all()
    assert batch["camera_extrinsics"].dtype == batch["camera_intrinsics"].dtype == torch.bfloat16
    assert batch["view_ids"].tolist() == [[0, 1]]
    assert batch["camera_extrinsics"][0, :, 0, 0, 3].tolist() == [1.0] * 5
    assert batch["camera_extrinsics"][0, :, 1, 0, 3].tolist() == [2.5, 3.5, 4.5, 5.5, 6.5]
    assert batch["camera_intrinsics"][0, 0, 0, 0, 0] == torch.tensor(10 * 256 / 19).bfloat16()
    assert batch["camera_intrinsics"][0, 0, 0, 1, 1] == torch.tensor(12 * 256 / 5).bfloat16()
    assert batch["video_timestamps"].tolist() == [[-4, -3, -2, -1, 0]]
    torch.testing.assert_close(batch["action_times"], torch.arange(1, 21)[None] / 20)
    torch.testing.assert_close(batch["prediction_dt"], torch.ones(1))
    assert batch["encoder_pose_target_ids"].tolist() == [[[0, -1], [4, -1], [0, -1], [0, -1], [0, -1]]]
    assert batch["target_ids"].tolist() == [[[0, -1]] * 5]
    assert batch["encoder_pose"].dtype == batch["decoder_pose"].dtype == torch.bfloat16
    assert batch["encoder_pose"][0, -1, 1, :7].tolist() == (np.arange(7) + 0.125).tolist()
    assert batch["encoder_pose_valid"].sum(-1).tolist() == [[[10, 7, 0, 0, 0]] * 5]
    assert batch["decoder_valid"].sum(-1).tolist() == [[10, 0, 0, 0, 0]]
    assert torch.equal(batch["decoder_valid"], batch["dim_valid"])
    assert torch.equal(batch["decoder_pose"][0, 0], batch["encoder_pose"][0, -1, 0])
    assert not batch["decoder_pose"][0, 1:].any()
    assert episode.frames[-1].pose.dtype == np.float32
    assert torch.equal(batch["text_context"][0], TEXT[0].expand(5, -1, -1))
    assert torch.equal(batch["text_context_mask"][0], TEXT[1].expand(5, -1))
    episode.reset()
    episode.observe(observation(30, head=2.0))
    episode.predict(model, cache, LOW, HIGH, "cpu")
    assert episode.frames[-1].extrinsics[0, 0, 3] == 1.0
    episode.new_task()
    episode.observe(observation(30, head=2.0))
    episode.predict(model, cache, LOW, HIGH, "cpu")
    assert episode.frames[-1].extrinsics[0, 0, 3] == 2.0


def test_decode_uses_one_measured_anchor_and_binarizes_grip():
    episode = LiberoPlusEpisode()
    episode.observe(observation(0))
    latest = episode.frames[-1]
    z = prediction()
    z[0, 0, :, 0, 0] = 0.25
    z[0, 0, 0, 0, 9] = 0
    actions = decode(z, LOW, HIGH, latest)
    for action in actions:
        np.testing.assert_allclose(action["ee_pose"], [1, 3, 3.25, 1, 0, 0, 0])
    np.testing.assert_array_equal(actions[0]["ee_joint_state"], [0])
    np.testing.assert_array_equal(actions[-1]["ee_joint_state"], [1])
    z[0, 0, -1, 0, 3:9] = 0
    with pytest.raises(ValueError, match="rigid transform"):
        decode(z, LOW, HIGH, latest)
    z[0, 0, -1, 0, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        decode(z, LOW, HIGH, latest)
    with pytest.raises(ValueError, match="shape"):
        decode(z[:, :, :-1], LOW, HIGH, latest)


def test_timing_uses_only_exact_captured_offsets():
    episode = LiberoPlusEpisode()
    episode.observe(observation(30))
    cache = SimpleNamespace(read=lambda _: TEXT)
    episode.predict(lambda **_: prediction(), cache, LOW, HIGH, "cpu")
    episode.observe(observation(51))
    episode.observe(observation(70))
    assert [frame.step for frame in episode.selected_frames()] == [30, 70]
    torch.testing.assert_close(inputs(episode.selected_frames(), TEXT, "cpu")["video_timestamps"],
                               torch.tensor([[-2.0, 0.0]]))
