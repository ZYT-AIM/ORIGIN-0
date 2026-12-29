#!/usr/bin/env bash
# Run the official local scheduler twice, with the same explicit GPU pool.
set -euo pipefail
if [[ $# -gt 1 || ( $# -eq 1 && $1 != --dry-run ) ]]; then
    echo "Usage: GPU_LIST=0,1 POLICY_ENV=origin SIM_ENV=RoboTwin bash scripts/robotwin/eval.sh [--dry-run]" >&2
    exit 2
fi
: "${GPU_LIST:?Set GPU_LIST to the assigned comma-separated GPU indices}"
: "${POLICY_ENV:?Set POLICY_ENV to the policy Conda environment}"
: "${SIM_ENV:?Set SIM_ENV to the simulator Conda environment}"
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
bench="$(cd "${ROBOTWIN_ROOT:-$root/../RoboTwin}" && pwd)"
if [[ ! -f "$bench/XPolicyLab/policy/ORIGIN_0/eval.sh" ]]; then
    echo "Run scripts/robotwin/install_adapter.sh first." >&2
    exit 2
fi
if [[ -n "${ORIGIN_0_AUDIT_DIR:-}" ]]; then
    echo "Use per-task audit directories with eval_task.sh, or unset ORIGIN_0_AUDIT_DIR." >&2
    exit 2
fi
source "$root/policy/ORIGIN_0/variant.sh"
if [[ $# -eq 0 ]]; then
    assets="$(cd "${ORIGIN_0_ASSETS:-assets}" && pwd)"
    export ORIGIN_0_ASSETS="$assets"
fi
export EVAL_ENV_TYPE=sim
config="$(mktemp --suffix=.yml)"
trap 'rm -f -- "$config"' EXIT
python - "$bench/env_cfg/eval/all_tasks.yml" "$root/scripts/robotwin/tasks.txt" "$GPU_LIST" > "$config" <<'PY'
from pathlib import Path
import re
import sys
import yaml

schedule, catalog, devices = sys.argv[1:]
if not re.fullmatch(r"(0|[1-9][0-9]*)(,(0|[1-9][0-9]*))*", devices):
    raise SystemExit("Expected comma-separated GPU indices")
gpus = list(map(int, devices.split(",")))
if len(gpus) != len(set(gpus)):
    raise SystemExit("Repeated GPU index")
tasks = yaml.safe_load(Path(schedule).read_text())["tasks"]
expected = {line.split()[0] for line in Path(catalog).read_text().splitlines()
            if line.strip() and not line.startswith("#")}
if not isinstance(tasks, list) or len(tasks) != 50 or len(expected) != 50 or set(tasks) != expected:
    raise SystemExit("Expected the 50 distinct RoboTwin tasks from the evaluation catalog")
yaml.safe_dump(dict(tasks=tasks, gpu_ids=gpus, jobs_per_gpu=1, num_workers=1,
                    enable_remote=False), sys.stdout)
PY

run_domain() {
    bash "$bench/scripts/eval_policy.sh" multitask --config "$config" \
        --policy-name ORIGIN_0 --ckpt-name "$ORIGIN_0_VARIANT" \
        --policy-conda-env "$POLICY_ENV" --eval-env-conda-env "$SIM_ENV" \
        --env-cfg-type aloha_agilex --action-type ee --seed 0 --frequency 15 \
        --task-config "$1" --instruction-type "$2" --test-num 100 --expert-check \
        --fail-fast "${@:3}"
}
run_domain demo_clean seen "$@"
run_domain demo_randomized unseen "$@"
