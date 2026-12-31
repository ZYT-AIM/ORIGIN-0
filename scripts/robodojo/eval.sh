#!/usr/bin/env bash
# Run the official RoboDojo benchmark for seeds 0, 1 and 2.
set -euo pipefail
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --dry-run ) ]]; then
    echo "Usage: GPU_LIST=0,1 POLICY_ENV=origin SIM_ENV=RoboDojo bash scripts/robodojo/eval.sh [--dry-run]" >&2
    exit 2
fi
: "${GPU_LIST:?Set GPU_LIST to the assigned comma-separated GPU indices}"
: "${POLICY_ENV:?Set POLICY_ENV to the policy Conda environment}"
: "${SIM_ENV:?Set SIM_ENV to the simulator Conda environment}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
bench="$(cd "${ROBODOJO_ROOT:-$root/../RoboDojo}" && pwd)"
if [[ ! -f "$bench/XPolicyLab/policy/ORIGIN_0/eval.sh" || ! -f "$bench/scripts/robodojo.sh" ]]; then
    echo "Run scripts/robodojo/install_adapter.sh first." >&2
    exit 2
fi
source "$root/policy/ORIGIN_0/robodojo_variant.sh"
python - "$GPU_LIST" <<'PY'
import re
import sys

devices = sys.argv[1]
if not re.fullmatch(r"(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*", devices):
    raise SystemExit("Expected comma-separated GPU indices")
gpus = list(map(int, devices.split(",")))
if len(gpus) != len(set(gpus)):
    raise SystemExit("Repeated GPU index")
PY
assets="$(cd "${ORIGIN_0_ASSETS:-$root/assets}" && pwd)"
export ORIGIN_0_ASSETS="$assets"
PYTHONPATH="$root/src${PYTHONPATH:+:$PYTHONPATH}" python - "$ORIGIN_0_VARIANT" <<'PY'
from pathlib import Path
import os
import sys
from origin_0 import download

variant = sys.argv[1]
root = Path(os.environ["ORIGIN_0_ASSETS"])
manifest = download.HERE / "assets.sha256"
needed = []
if variant == "cotrain_pretrain_robodojo":
    needed.extend((key, digest) for key, digest in download.entries(manifest, "pretrain")
                  if key.startswith("shared/pretrained/"))
    needed.extend((key, digest) for key, digest in download.entries(manifest, "robodojo")
                  if key.startswith(("robodojo/inference/embodiment/",
                                     "robodojo/inference/text_embeds/")))
else:
    needed.extend((key, digest) for key, digest in download.entries(manifest, "robodojo")
                  if key.startswith("robodojo/inference/"))
download.prepare(root, needed, offline=True)
PY
python - "$bench/scripts/internal/task_inventory.py" "$root/scripts/robodojo/tasks.txt" <<'PY'
from pathlib import Path
import subprocess
import sys

inventory, catalog = sys.argv[1:]
expected = [line.split()[0] for line in Path(catalog).read_text().splitlines()
            if line.strip() and not line.startswith("#")]
if len(expected) != 54 or len(set(expected)) != 54:
    raise SystemExit("Expected the 54 distinct runnable RoboDojo tasks from the evaluation catalog")
actual = subprocess.check_output(
    [sys.executable, inventory, "--only-runnable"], text=True).split()
if actual != expected:
    raise SystemExit("RoboDojo checkout tasks do not match scripts/robodojo/tasks.txt")
PY
export EVAL_ENV_TYPE=sim
for seed in 0 1 2; do
    bash "$bench/scripts/robodojo.sh" benchmark \
        --policy-dir "$bench/XPolicyLab/policy/ORIGIN_0" \
        --ckpt "$ORIGIN_0_VARIANT" --policy-env "$POLICY_ENV" --eval-env "$SIM_ENV" \
        --env-cfg arx_x5 --action-type ee --seed "$seed" \
        --eval-num native --gpu-ids "$GPU_LIST" \
        --tasks-file "$root/scripts/robodojo/tasks.txt" \
        --run-id "origin0-${ORIGIN_0_VARIANT}-seed${seed}" \
        ${1:+"$1"}
done
