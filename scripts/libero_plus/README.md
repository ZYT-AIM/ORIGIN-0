# LIBERO-Plus inference with ORIGIN-0

## Install & Download

Install ORIGIN-0 in a Python 3.12 policy environment with PyTorch 2.8 and FlashAttention 2 built for the installed CUDA/PyTorch stack. The LIBERO-Plus assets are hosted at [ZYT-AI/ORIGIN-0](https://huggingface.co/ZYT-AI/ORIGIN-0/tree/main).

```bash
python -m pip install -r requirements.txt
export ORIGIN_0_ASSETS="$PWD/assets"
origin-download --group libero_plus
origin-download --offline --group libero_plus
```

```text
Libero-plus/inference/post-trained-ckpt/step_040000.pt
Libero-plus/inference/stats/eef.json
shared/umt5/
```

The policy uses the 40,000-step EMA model, its matching EEF quantile statistics, and the shared UMT5 encoder and tokenizer. Files are verified by SHA-256. For a local mirror, use `origin-download --group libero_plus --source /path/to/mirror`.

## Inference

```bash
python scripts/libero_plus/example_observation.py > observation.json
origin-infer observation.json --benchmark libero_plus --device cuda > actions.json
```

The example demonstrates the input schema, not a benchmark rollout. For streaming, use `origin_0.Policy.from_pretrained(benchmark="libero_plus", device="cuda")`, reset at each episode, observe at 20 Hz, and request a 20-action chunk at each one-second replan. The input includes both RGB cameras with intrinsics and camera-to-world extrinsics, the base transform, the EEF pose and gripper state, and seven Panda joint positions. Each action contains a world-frame `ee_pose` with a WXYZ quaternion and a binary `ee_joint_state`.

## Benchmark

The evaluator is included in this repository. It runs the LIBERO-Plus simulator and the ORIGIN-0 policy in separate processes on the same host. It does not require a precomputed text cache.

### Setup

Use separate Python 3.12 policy and Python 3.11 simulator environments. Install PyTorch 2.8 and a compatible FlashAttention 2 build in the policy environment. The simulator needs EGL (or OSMesa for CPU rendering) and the ImageMagick MagickWand shared library for sensor noise. Run from the ORIGIN-0 repository root:

```bash
export POLICY_PYTHON=/path/to/policy/bin/python
export SIM_PYTHON=/path/to/simulator/bin/python
export ORIGIN_0_ASSETS="$PWD/assets"
export LIBERO_PLUS_ROOT="$PWD/../LIBERO-plus"
export XPOLICYLAB_ROOT="$PWD/../XPolicyLab"
bash scripts/libero_plus/install_adapter.sh
```

The installer obtains the [LIBERO-Plus simulator](https://github.com/sylvestf/LIBERO-plus), its [public simulator assets](https://huggingface.co/datasets/Sylvest/LIBERO-plus/tree/main), and [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab). It verifies the expected simulator source, task and initial-state catalog, archive contents, and released model assets. It does not overwrite a different checkout or adapter. Use `--offline` to verify existing checkouts, assets, and Python environments without downloading or installing anything.

### Run one task

```bash
bash scripts/libero_plus/eval_task.sh libero_goal 612 --output "$PWD/libero-plus-task"
```

The runner starts and stops its own local policy server. Use an unused output directory. The default renderer is EGL; pass `--render osmesa` for software rendering. The case result is recorded in `cases.jsonl` and the summary in `summary.json`.

### Evaluate the full benchmark

```bash
bash scripts/libero_plus/eval.sh --dry-run
bash scripts/libero_plus/eval.sh --output "$PWD/libero-plus-full"
```

For parallel evaluation, run disjoint shards in separate processes with distinct device assignments and output directories. For example, run these two commands on separate available GPUs or hosts with the same software and renderer:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/libero_plus/eval.sh --num-shards 2 --shard-index 0 --output "$PWD/libero-plus-0"
CUDA_VISIBLE_DEVICES=1 bash scripts/libero_plus/eval.sh --num-shards 2 --shard-index 1 --output "$PWD/libero-plus-1"
bash scripts/libero_plus/eval.sh --merge "$PWD/libero-plus-0" "$PWD/libero-plus-1" --output "$PWD/libero-plus-summary.json"
```

Each of the 10,030 tasks uses initial state 0, simulator seed 7, and 30 settle steps. The policy executes single-arm end-effector commands at 20 Hz, replanning once per second. Episode limits are 400 action steps for spatial, object, and goal tasks, and 700 for LIBERO-10. The runner records the policy seed for every task. Use `--policy-seed` to repeat the benchmark with a different base seed, keeping it the same across shards.

The reported historical 78.1% is the arithmetic mean of the seven category success rates, not the pooled success rate across tasks. `category_macro_success_rate` is a fraction in `summary.json`; multiply by 100 for percent. It is only emitted for the complete benchmark, and the merger rejects missing or duplicate cases. The policy samples its flow initialization; fresh runs may vary with seeds, hardware, and rendering backends.
