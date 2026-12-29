#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")/../.." && pwd)"
source "$here/policy/ORIGIN_0/variant.sh"
bench="${ROBOTWIN_ROOT:-$here/../RoboTwin}"
if [[ $# != 7 || ! $2 =~ ^(demo_clean|demo_randomized)$ || ! $3 =~ ^[1-9][0-9]*$ ]]; then
    echo "Usage: bash scripts/robotwin/eval_task.sh TASK demo_clean|demo_randomized COUNT POLICY_GPU ENV_GPU POLICY_ENV SIM_ENV" >&2
    exit 2
fi
ORIGIN_0_ASSETS="$(cd "${ORIGIN_0_ASSETS:-assets}" && pwd)"
export ORIGIN_0_ASSETS
policy="$bench/XPolicyLab/policy/ORIGIN_0"
[[ -f "$policy/eval.sh" && -f "$bench/scripts/eval_policy_xpolicylab.py" ]]
export ROBOTWIN_EVAL_ARGS_FILE="$(mktemp)"
trap 'rm -f -- "$ROBOTWIN_EVAL_ARGS_FILE"' EXIT
lang=seen
if [[ "$2" == demo_randomized ]]; then lang=unseen; fi
printf '%s\n' --task_config "$2" --instruction_type "$lang" --test_num "$3" --num_workers 1 --expert_check true --frequency 15 --eval_batch false > "$ROBOTWIN_EVAL_ARGS_FILE"
export EVAL_ENV_TYPE=sim
bash "$policy/eval.sh" RoboTwin "$1" "$ORIGIN_0_VARIANT" aloha_agilex ee 0 "$4" "$5" "$6" "$7"
