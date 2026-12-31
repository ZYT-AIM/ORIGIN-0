"""Single-episode ORIGIN-0 inference. No simulator or server imports."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch

from .asset_layout import (BENCHMARK, BENCHMARKS, COTRAIN, COTRAIN_ROBODOJO, DEFAULT,
                           LIBERO_PLUS, PRETRAIN_STATS, ROBODOJO, WEIGHTS, UMT5, inference_dir)
from .cache import TextCache
from .checkpoint import load_libero_plus, load_policy, load_robodojo
from .conditioning import (pretrain_robotwin_endpoints, read_libero_plus_stats,
                           read_pretrain_robodojo_stats, read_quantile_stats, read_stats)
from .geometry import load_x5_embodiment, verified_mount
from .libero_plus import LiberoPlusEpisode
from .online import OnlineText
from .runtime import Episode, RobodojoEpisode


class Policy:
    def __init__(self, network, cache, endpoints, mount, device, variant, benchmark=BENCHMARK):
        self.network = network
        self.cache = cache
        self.endpoints = endpoints
        self.mount = mount
        self.device = device
        self.variant = variant
        self.benchmark = benchmark
        self.reset()

    @classmethod
    def from_pretrained(cls, assets=None, *, device="cpu", benchmark=BENCHMARK, variant=DEFAULT,
                        text_cache_dir=None):
        root = Path(assets or os.environ.get("ORIGIN_0_ASSETS", "assets")).expanduser()
        release = root / inference_dir(benchmark)
        device = torch.device(device)
        if device.type not in ("cuda", "cpu"):
            raise ValueError("Use cpu or cuda")
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            raise ValueError("BF16 CUDA device required")
        if benchmark == LIBERO_PLUS:
            if variant not in (DEFAULT, LIBERO_PLUS):
                raise ValueError("LIBERO-Plus inference uses libero_plus")
            endpoints = read_libero_plus_stats(release / "stats")
            network = load_libero_plus(root, device)
            cache = (TextCache([text_cache_dir]) if text_cache_dir
                     else OnlineText(root / UMT5, device, batch_size=2))
            return cls(network, cache, endpoints, None, device, LIBERO_PLUS, LIBERO_PLUS)
        if text_cache_dir is not None:
            raise ValueError("A custom text cache is only supported for LIBERO-Plus")
        if benchmark == ROBODOJO:
            if variant in (DEFAULT, ROBODOJO):
                variant = ROBODOJO
            elif variant != COTRAIN_ROBODOJO:
                raise ValueError("RoboDojo inference uses robodojo or cotrain_pretrain_robodojo")
            calib = load_x5_embodiment(release / "embodiment")
            cache = TextCache([release / "text_embeds"])
            if variant == COTRAIN_ROBODOJO:
                low, high = read_pretrain_robodojo_stats(root / PRETRAIN_STATS)
                network = load_policy(root, device, variant)
            else:
                low, high = read_quantile_stats(release / "stats")
                network = load_robodojo(root, device)
            return cls(network, cache, (low, high), calib, device, variant, ROBODOJO)
        if variant not in (DEFAULT, COTRAIN):
            raise ValueError("RoboTwin inference uses robotwin_clean or cotrain_pretrain_robotwin")
        if variant == COTRAIN:
            endpoints = pretrain_robotwin_endpoints(root / PRETRAIN_STATS)
        else:
            stats = read_stats(release / "stats")
            endpoints = np.stack([stats["eef/left"], stats["eef/right"]], axis=1)
        mount = verified_mount(release / "embodiment")
        network = load_policy(root, device, variant)
        cache = OnlineText(root / UMT5, device)
        return cls(network, cache, endpoints, mount, device, variant, BENCHMARK)

    def reset(self):
        if self.benchmark == LIBERO_PLUS:
            if hasattr(self, "episode"):
                self.episode.reset()
            else:
                self.episode = LiberoPlusEpisode()
        elif self.benchmark == ROBODOJO:
            self.episode = RobodojoEpisode(self.mount)
        else:
            self.episode = Episode(self.mount)

    def observe(self, observation):
        self.episode.observe(observation)

    def predict(self):
        if self.benchmark in (ROBODOJO, LIBERO_PLUS):
            low, high = self.endpoints
            return self.episode.predict(self.network, self.cache, low, high, self.device)
        return self.episode.predict(self.network, self.cache, self.endpoints, self.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observation", type=Path, help="First observation as JSON")
    parser.add_argument("--assets")
    parser.add_argument("--benchmark", choices=BENCHMARKS, default=BENCHMARK)
    parser.add_argument("--variant", choices=WEIGHTS, default=os.environ.get("ORIGIN_0_VARIANT", DEFAULT))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--text-cache-dir", type=Path)
    args = parser.parse_args()
    obs = json.loads(args.observation.read_text(encoding="utf8"))
    for camera in obs["vision"].values():
        if "color" in camera:
            rgb = np.asarray(camera["color"])
            if rgb.dtype.kind not in "iu" or rgb.min() < 0 or rgb.max() > 255:
                raise ValueError("Expected RGB bytes")
            camera["color"] = rgb.astype(np.uint8)
    policy = Policy.from_pretrained(args.assets, device=args.device, benchmark=args.benchmark,
                                    variant=args.variant, text_cache_dir=args.text_cache_dir)
    policy.observe(obs)
    print(json.dumps(policy.predict(), default=lambda x: x.tolist(), allow_nan=False))


if __name__ == "__main__":
    main()
