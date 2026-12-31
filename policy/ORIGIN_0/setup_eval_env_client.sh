#!/bin/bash
set -euo pipefail

bench_name=${1}
task_name=${2}
ckpt_name=${3}
env_cfg_type=${4}
action_type=${5}
seed=${6}
env_gpu_id=${7}
eval_env_conda_env=${8}
additional_info=${9}
policy_server_port=${10}
policy_server_ip=${11:-"localhost"}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"

policy_name="$(basename "${SCRIPT_DIR}")"
if [[ "$bench_name" == RoboDojo ]]; then
    yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy_robodojo.yml"
else
    yaml_file="${XPL_ROOT}/policy/${policy_name}/deploy.yml"
fi

if [[ "$bench_name" == RoboTwin ]]; then
# RoboTwin merges additional_info last. Reject contradictory CLI settings.
if [[ -n "${ROBOTWIN_EVAL_ARGS_FILE:-}" ]]; then
    mapfile -t args < "$ROBOTWIN_EVAL_ARGS_FILE"
    for i in "${!args[@]}"; do
        case "${args[i]}" in
            --frequency) [[ "${args[i+1]:-}" == 15 ]] || exit 2 ;;
            --num_workers) [[ "${args[i+1]:-}" == 1 ]] || exit 2 ;;
            --eval_batch) [[ "${args[i+1]:-}" =~ ^(false|False|0)$ ]] || exit 2 ;;
        esac
    done
fi
[[ "$bench_name/$env_cfg_type/$action_type" == RoboTwin/aloha_agilex/ee ]] || exit 2
# Check the client environment independently of the policy interpreter.
(
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$eval_env_conda_env"
    PYTHONPATH="$BENCH_ROOT:$XPL_ROOT${PYTHONPATH:+:$PYTHONPATH}" python - "$env_cfg_type" <<'PY'
import sys
from XPolicyLab.utils.process_data import get_action_dim
if get_action_dim(sys.argv[1], "ee") != 16:
    raise ValueError("Incompatible Aloha-AgileX action schema")
PY
)
additional_info+=",frequency=15,num_workers=1,action_type=ee"
elif [[ "$bench_name/$env_cfg_type/$action_type" == RoboDojo/arx_x5/ee ]]; then
    additional_info+=",action_type=ee,bench_name=RoboDojo"
else
    echo "Expected RoboTwin aloha_agilex ee or RoboDojo arx_x5 ee" >&2
    exit 2
fi

echo "[CLIENT] policy=${policy_name}, task=${task_name}, server=${policy_server_ip}:${policy_server_port}"

bash "${UTILS_DIR}/setup_env_client.sh" \
    "${UTILS_DIR}" \
    "${yaml_file}" \
    "${eval_env_conda_env}" \
    "${policy_server_port}" \
    "${bench_name}" \
    "${task_name}" \
    "${env_cfg_type}" \
    "${policy_name}" \
    "${additional_info}" \
    "${BENCH_ROOT}" \
    "${seed}" \
    "${env_gpu_id}" \
    "${policy_server_ip}"
