# LIBERO-Plus setup

Use separate Python 3.12 policy and Python 3.11 simulator environments. The policy requires PyTorch 2.8 and a compatible FlashAttention 2 build for CUDA inference. The simulator requires EGL or OSMesa and ImageMagick MagickWand.

From the ORIGIN-0 repository root, set the environment paths:

```bash
export POLICY_PYTHON=/path/to/policy/bin/python
export SIM_PYTHON=/path/to/simulator/bin/python
export ORIGIN_0_ASSETS="$PWD/assets"
export LIBERO_PLUS_ROOT="$PWD/../LIBERO-plus"
export XPOLICYLAB_ROOT="$PWD/../XPolicyLab"
```

The installer fetches the pinned [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) and [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) checkouts if missing. Use `--offline` to verify an existing installation.

See the [repository README](../../README.md#libero-plus) for installation and evaluation commands. Run `bash scripts/libero_plus/eval.sh --help` for renderer and sharding options.
