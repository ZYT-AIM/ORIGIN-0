#!/usr/bin/env bash
# Prepare an optional, pinned simulator checkout. Keep simulator assets separate.
set -euo pipefail
here="$(cd "$(dirname "$0")/../.." && pwd)"
bench="${ROBODOJO_ROOT:-$here/../RoboDojo}"
bench_rev=d419d611ff7c5541be986c43e63420fa70e792c8
xpl_rev=4973a1a674081d36e87e2840e10fa335c0a0fe4c
checkout() {
    local folder=$1 url=$2 rev=$3
    if [[ ! -e "$folder" ]]; then
        git clone --no-checkout "$url" "$folder"
        GIT_LFS_SKIP_SMUDGE=1 git -C "$folder" checkout --detach "$rev"
    fi
    if [[ "$(git -C "$folder" rev-parse HEAD)" != "$rev" ]]; then
        echo "Existing checkout at $folder has a different revision. Use a fresh ROBODOJO_ROOT." >&2
        exit 1
    fi
}
checkout "$bench" https://github.com/RoboDojo-Benchmark/RoboDojo.git "$bench_rev"
xpl="$bench/XPolicyLab"
if [[ -d "$xpl" && ! -e "$xpl/.git" && -z "$(ls -A "$xpl")" ]]; then
    GIT_LFS_SKIP_SMUDGE=1 git -C "$bench" submodule update --init -- XPolicyLab
fi
checkout "$xpl" https://github.com/XPolicyLab/XPolicyLab.git "$xpl_rev"
for required in "$bench/scripts/robodojo.sh" "$bench/scripts/internal/task_inventory.py" \
                "$xpl/setup_policy_server.py" "$xpl/utils/setup_env_client.sh"; do
    [[ -s "$required" ]] || { echo "Incomplete checkout. Missing $required" >&2; exit 1; }
done
src="$here/policy/ORIGIN_0"
dst="$xpl/policy/ORIGIN_0"
if [[ -e "$dst" || -L "$dst" ]]; then
    [[ ! -L "$dst" ]] && diff -qr --exclude=__pycache__ --exclude=assets --exclude=checkpoints "$src" "$dst" ||
        { echo "Adapter differs. Preserve this checkout and use a fresh ROBODOJO_ROOT." >&2; exit 1; }
else
    python - "$src" "$dst" <<'PYTHON'
import shutil
import sys

shutil.copytree(sys.argv[1], sys.argv[2],
                ignore=shutil.ignore_patterns("assets", "checkpoints", "__pycache__"))
PYTHON
fi
ORIGIN_0_SOURCE="$here" bash "$dst/install.sh"
echo "Policy ready. Follow RoboDojo setup for simulator dependencies and assets in a separate environment."
