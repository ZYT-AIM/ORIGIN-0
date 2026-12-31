import argparse
import asyncio
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from XPolicyLab.policy.ORIGIN_0.model import Model
from client_server.ws.model_server import PolicyServer, PolicyServerConfig


class EvaluationPolicy(Model):
    def __init__(self, config):
        super().__init__(config)
        self.policy_seed = None

    def prepare_case(self, case_meta=None):
        seed = (case_meta or {}).get("policy_seed")
        if type(seed) is not int or not 0 <= seed < 2**32:
            raise ValueError("Expected an unsigned 32-bit policy seed")
        info = super().prepare_case(case_meta)
        self.policy_seed = seed
        return dict(info, policy_seed=seed)

    def reset(self):
        super().reset()
        if self.policy_seed is not None:
            random.seed(self.policy_seed)
            np.random.seed(self.policy_seed)
            torch.manual_seed(self.policy_seed)
            if self.libero.device.type == "cuda":
                torch.cuda.manual_seed_all(self.policy_seed)


async def serve(cfg, ready):
    model = EvaluationPolicy(cfg)
    server = PolicyServer(model, PolicyServerConfig(host="127.0.0.1", port=0,
                                                    ws_ping_interval_s=None, ws_ping_timeout_s=None))
    await server.start()
    try:
        with ready.open("x", encoding="utf-8") as handle:
            json.dump({"pid": os.getpid(), "url": server.url, "torch": str(torch.__version__),
                       "device": (torch.cuda.get_device_name(model.libero.device)
                                  if model.libero.device.type == "cuda" else "cpu")}, handle)
        await server.serve_forever()
    finally:
        await server.stop()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--ready", type=Path, required=True)
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[2] / "policy/ORIGIN_0/deploy_libero_plus.yml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg.update(assets_dir=str(args.assets.resolve()), device=args.device)
    try:
        asyncio.run(serve(cfg, args.ready))
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
