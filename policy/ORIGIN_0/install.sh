#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
if [[ -z "${VIRTUAL_ENV:-}" && -z "${CONDA_PREFIX:-}" ]]; then
    echo "Activate a dedicated policy environment first." >&2
    exit 2
fi
[[ ${1:-eval} == eval ]] || { echo "Only eval is supported" >&2; exit 2; }

pip_args=()
if [[ "${ORIGIN_0_OFFLINE:-0}" == 1 ]]; then
    pip_args+=(--no-index --no-build-isolation)
fi
if [[ -n "${ORIGIN_0_SOURCE:-}" ]]; then
    if [[ ! -f "$ORIGIN_0_SOURCE/pyproject.toml" || ! -f "$ORIGIN_0_SOURCE/src/origin_0/runtime.py" ]]; then
        echo "Set ORIGIN_0_SOURCE to the absolute path of the ORIGIN_0 checkout." >&2
        exit 2
    fi
    python -m pip install "${pip_args[@]}" -e "$ORIGIN_0_SOURCE"
else
    python - <<'PY'
from importlib.metadata import PackageNotFoundError, version

try:
    installed = version("origin-0")
except PackageNotFoundError:
    installed = None
if installed != "1.4.2":
    raise SystemExit("Install the origin-0 1.4.2 wheel or set ORIGIN_0_SOURCE to a local checkout.")
PY
fi
python -m pip install "${pip_args[@]}" -e ../..
python -c 'import XPolicyLab, tokenizers; from origin_0 import Policy'
