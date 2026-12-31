#!/usr/bin/env bash
# Launch one RoboDojo task through the installed XPolicyLab adapter.
set -euo pipefail
if [[ $# -ne 6 ]]; then
    echo "Usage: bash scripts/robodojo/eval_task.sh <task> <seed> <policy_gpu> <env_gpu> <policy_env> <sim_env>" >&2
    exit 2
fi
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
bench="$(cd "${ROBODOJO_ROOT:-$root/../RoboDojo}" && pwd)"
if [[ ! -f "$bench/XPolicyLab/policy/ORIGIN_0/eval.sh" || ! -f "$bench/scripts/robodojo.sh" ]]; then
    echo "Run scripts/robodojo/install_adapter.sh first." >&2
    exit 2
fi
source "$root/policy/ORIGIN_0/robodojo_variant.sh"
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
export EVAL_ENV_TYPE="${EVAL_ENV_TYPE:-sim}"
exec bash "$bench/scripts/robodojo.sh" eval \
    --policy-dir "$bench/XPolicyLab/policy/ORIGIN_0" \
    --task "$1" --ckpt "$ORIGIN_0_VARIANT" --policy-env "$5" --eval-env "$6" \
    --env-cfg arx_x5 --action-type ee --seed "$2" \
    --policy-gpu "$3" --env-gpu "$4" --eval-num native
