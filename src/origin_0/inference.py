"""Single-episode RoboTwin inference. No simulator or server imports."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .asset_layout import BENCHMARK, DEFAULT, WEIGHTS, UMT5, inference_dir
from .checkpoint import load_policy
from .conditioning import read_stats
from .geometry import verified_mount
from .online import OnlineText
from .runtime import Episode


class Policy:
    def __init__(self, network, cache, endpoints, mount, device, variant):
        self.network = network
        self.cache = cache
        self.endpoints = endpoints
        self.mount = mount
        self.device = device
        self.variant = variant
        self.reset()

    @classmethod
    def from_pretrained(cls, assets=None, *, device="cpu", benchmark=BENCHMARK, variant=DEFAULT):
        root = Path(assets or os.environ.get("ORIGIN_0_ASSETS", "assets")).expanduser()
        release = root / inference_dir(benchmark)
        device = torch.device(device)
        if device.type not in ("cuda", "cpu"):
            raise ValueError("Use cpu or cuda")
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 CUDA device required")
        stats = read_stats(release / "stats")
        endpoints = np.stack([stats["eef/left"], stats["eef/right"]], axis=1)
        mount = verified_mount(release / "embodiment")
        network = load_policy(root, device, variant)
        cache = OnlineText(root / UMT5, device)
        return cls(network, cache, endpoints, mount, device, variant)

    def reset(self):
        self.episode = Episode(self.mount)

    def observe(self, observation):
        self.episode.observe(observation)

    def predict(self):
        return self.episode.predict(self.network, self.cache, self.endpoints, self.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path, help="First 15 Hz observation as JSON")
    parser.add_argument("--assets")
    parser.add_argument("--benchmark", choices=[BENCHMARK], default=BENCHMARK)
    parser.add_argument("--variant", choices=WEIGHTS, default=os.environ.get("ORIGIN_0_VARIANT", DEFAULT))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    obs = json.loads(args.observation.read_text(encoding="utf8"))
    for camera in obs["vision"].values():
        if "color" in camera:
            rgb = np.asarray(camera["color"])
            if rgb.dtype.kind not in "iu" or rgb.min() < 0 or rgb.max() > 255:
                raise ValueError("Expected RGB bytes")
            camera["color"] = rgb.astype(np.uint8)
    policy = Policy.from_pretrained(args.assets, device=args.device,
                                    benchmark=args.benchmark, variant=args.variant)
    policy.observe(obs)
    print(json.dumps(policy.predict(), default=lambda x: x.tolist(), allow_nan=False))


if __name__ == "__main__":
    main()
