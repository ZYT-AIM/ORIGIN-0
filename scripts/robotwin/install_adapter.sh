#!/usr/bin/env bash
# Prepare an optional, pinned simulator checkout. Keep simulator assets separate.
set -euo pipefail
here="$(cd "$(dirname "$0")/../.." && pwd)"
bench="${ROBOTWIN_ROOT:-$here/../RoboTwin}"
bench_rev=11702113eb0ef07d57222e2de88770d020b925c5
xpl_rev=e17e8b0934d193374a1aa16d90c9f0c64ca46d2e
checkout() {
    local folder=$1 url=$2 rev=$3
    if [[ ! -e "$folder" ]]; then
        git clone --no-checkout "$url" "$folder"
        GIT_LFS_SKIP_SMUDGE=1 git -C "$folder" checkout --detach "$rev"
    fi
    if [[ "$(git -C "$folder" rev-parse HEAD)" != "$rev" ]]; then
        echo "Existing checkout at $folder has a different revision. Use a fresh ROBOTWIN_ROOT." >&2
        exit 1
    fi
}
checkout "$bench" https://github.com/RoboTwin-Platform/RoboTwin.git "$bench_rev"
xpl="$bench/XPolicyLab"
if [[ -d "$xpl" && ! -e "$xpl/.git" && -z "$(ls -A "$xpl")" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git -C "$bench" submodule update --init -- XPolicyLab
fi
checkout "$xpl" https://github.com/XPolicyLab/XPolicyLab.git "$xpl_rev"
for required in "$bench/scripts/eval_policy.sh" "$bench/env_cfg/robot/_robot_info.json" "$xpl/utils/robot/_robot_info.json" "$xpl/setup_policy_server.py"; do
    [[ -s "$required" ]] || { echo "Incomplete checkout. Missing $required" >&2; exit 1; }
done
src="$here/policy/ORIGIN_0"
dst="$xpl/policy/ORIGIN_0"
if [[ -e "$dst" || -L "$dst" ]]; then
    [[ ! -L "$dst" ]] && diff -qr --exclude=__pycache__ --exclude=assets --exclude=checkpoints "$src" "$dst" ||
        { echo "Adapter differs. Preserve this checkout and use a fresh ROBOTWIN_ROOT." >&2; exit 1; }
else
    python - "$src" "$dst" <<'PYTHON'
import shutil
import sys

shutil.copytree(sys.argv[1], sys.argv[2],
                ignore=shutil.ignore_patterns("assets", "checkpoints", "__pycache__"))
PYTHON
fi
ORIGIN_0_SOURCE="$here" bash "$dst/install.sh"
echo "Policy ready. Follow RoboTwin setup for simulator dependencies and assets in a separate environment."
