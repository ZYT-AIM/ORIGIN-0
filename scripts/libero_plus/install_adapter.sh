set -euo pipefail

usage() {
    printf '%s\n' \
        'Usage: bash scripts/libero_plus/install_adapter.sh [--offline | --offline-snapshot]' \
        'Export absolute LIBERO_PLUS_ROOT, XPOLICYLAB_ROOT, ORIGIN_0_ASSETS, POLICY_PYTHON and SIM_PYTHON.' \
        'LIBERO_PLUS_ROOT contains libero/libero; XPOLICYLAB_ROOT is named XPolicyLab and contains setup_policy_server.py.' \
        'Use separate Python 3.12 policy and Python 3.11 simulator environments; use venvs for online installation.' \
        'Public mode acquires pinned sources and checksum-verified upstream assets; existing files are not replaced.' \
        'Preinstall FlashAttention 2 for the policy Torch 2.8/CUDA build, and provide EGL or OSMesa and libMagickWand on the simulator host.' \
        'Use --offline for existing pinned checkouts, assets and environments; no downloads or pip installs.' \
        'Use --offline-snapshot for the verified vendored snapshot instead of pinned Git checkouts; this mode also accepts a Python 3.12 simulator.' \
        'For that snapshot, export LIBERO_PLUS_SOURCE_MODE=offline-snapshot for subsequent evaluation; never label it public.' \
        'The five paths remain caller-owned and must also be exported when invoking the evaluator.' \
        'Success emits one source provenance JSON object to stdout. Diagnostics go to stderr.'
}

fail() {
    printf '[libero-plus] %s\n' "$*" >&2
    exit 1
}

case "${1:-}" in
    '') offline=0; mode=public ;;
    --offline) offline=1; mode=public ;;
    --offline-snapshot) offline=1; mode=offline-snapshot ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || fail 'Expected at most one mode flag.'
[[ ${LIBERO_PLUS_SOURCE_MODE:-$mode} == "$mode" ]] || fail 'LIBERO_PLUS_SOURCE_MODE conflicts with the installer flag.'
export LIBERO_PLUS_SOURCE_MODE="$mode"

for name in LIBERO_PLUS_ROOT XPOLICYLAB_ROOT ORIGIN_0_ASSETS POLICY_PYTHON SIM_PYTHON; do
    [[ ${!name:-} == /* ]] || fail "Set $name to an absolute path."
    export "$name"
done
[[ -x $POLICY_PYTHON && -x $SIM_PYTHON ]] || fail 'POLICY_PYTHON and SIM_PYTHON must be executable.'
[[ $(basename "$XPOLICYLAB_ROOT") == XPolicyLab ]] || fail 'Name the XPolicyLab checkout XPolicyLab.'

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
project=$(cd -- "$here/../.." && pwd -P)
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
policy_prefix=$("$POLICY_PYTHON" -c 'import os, sys; print(os.path.realpath(sys.prefix))')
sim_prefix=$("$SIM_PYTHON" -c 'import os, sys; print(os.path.realpath(sys.prefix))')
[[ $policy_prefix != "$sim_prefix" ]] || fail 'Policy and simulator interpreters must use distinct environments.'
"$POLICY_PYTHON" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 12) else "Policy requires Python 3.12.")'
"$SIM_PYTHON" -c 'import sys; accepted = {(3, 11), (3, 12)} if sys.argv[1] == "offline-snapshot" else {(3, 11)}; sys.exit(0 if sys.version_info[:2] in accepted else "Simulator requires Python 3.11 (or 3.12 in offline-snapshot mode).")' "$mode"

source_cli() {
    "$POLICY_PYTHON" "$here/sources.py" --mode "$mode" "$@"
}

acquire() {
    local dest=$1 url=$2 pin=$3
    if [[ ! -e $dest && ! -L $dest ]]; then
        printf '[libero-plus] Cloning %s at %s\n' "$url" "$pin" >&2
        GIT_TERMINAL_PROMPT=0 git clone --no-checkout -- "$url" "$dest" >&2
        GIT_TERMINAL_PROMPT=0 GIT_LFS_SKIP_SMUDGE=1 git -C "$dest" checkout --detach "$pin" >&2
    fi
}

if (( ! offline )); then
    mapfile -t refs < <(PYTHONPATH="$here" "$POLICY_PYTHON" -c 'import sources as s; print(s.LIBERO_URL, s.LIBERO_PIN, s.XPL_URL, s.XPL_PIN, s.ASSETS_URL, sep="\n")')
    [[ ${#refs[@]} == 5 ]] || fail 'Cannot read the public source references.'
    acquire "$LIBERO_PLUS_ROOT" "${refs[0]}" "${refs[1]}"
    acquire "$XPOLICYLAB_ROOT" "${refs[2]}" "${refs[3]}"
    source_cli --code-only >&2
    sim_assets="$LIBERO_PLUS_ROOT/libero/libero/assets"
    if [[ ! -e $sim_assets && ! -L $sim_assets ]]; then
        printf '[libero-plus] Downloading the upstream simulator archive.\n' >&2
        "$POLICY_PYTHON" - "$here" "${refs[4]}" "$LIBERO_PLUS_ROOT" <<'PYTHON'
from pathlib import Path
import subprocess
import sys
import tempfile

sys.path.insert(0, sys.argv[1])
from sources import install_sim_assets

root = Path(sys.argv[3])
with tempfile.TemporaryDirectory(prefix=".download-", dir=root) as directory:
    archive = Path(directory) / "assets.zip"
    subprocess.run(["curl", "--fail", "--show-error", "--location", "--proto", "=https",
                    "--proto-redir", "=https", "--connect-timeout", "20", "--retry", "2",
                    "--output", str(archive), sys.argv[2]], check=True)
    install_sim_assets(root, archive)
PYTHON
    fi
fi

printf '[libero-plus] Verifying %s source, task data and simulator assets.\n' "$mode" >&2
provenance=$(source_cli)
if (( ! offline )); then
    "$POLICY_PYTHON" -m pip --require-virtualenv install -r "$here/requirements-policy.txt" >&2
    "$SIM_PYTHON" -m pip --require-virtualenv install -r "$here/requirements-sim.txt" >&2
fi

runtime_versions() {
    "$1" - "$2" "$mode" <<'PYTHON'
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys

manifest = Path(sys.argv[1])
expected = dict(line.split("==") for line in manifest.read_text().splitlines() if line)
actual = {}
for name, required in expected.items():
    try:
        actual[name] = version(name)
    except PackageNotFoundError:
        actual[name] = None
    if sys.argv[2] == "public" and (actual[name] or "").split("+")[0] != required:
        raise SystemExit(f"{manifest.name} requires {name} {required}; found {actual[name]}")
if manifest.name == "requirements-policy.txt":
    actual["flash-attn"] = version("flash-attn")
print(json.dumps({"python": sys.version.split()[0], "packages": actual}))
PYTHON
}

policy_runtime=$(runtime_versions "$POLICY_PYTHON" "$here/requirements-policy.txt")
sim_runtime=$(runtime_versions "$SIM_PYTHON" "$here/requirements-sim.txt")
policy_path="$project/src:$(dirname -- "$(realpath -- "$XPOLICYLAB_ROOT")"):$(realpath -- "$XPOLICYLAB_ROOT")"
PYTHONPATH="$policy_path" "$POLICY_PYTHON" -P - <<'PYTHON' >&2
from importlib.metadata import version

import torch
from client_server.ws.model_server import PolicyServer
from client_server.ws.protocol.messages import MessageType
from flash_attn import flash_attn_varlen_func
from origin_0 import Policy
from XPolicyLab.model_template import ModelTemplate

if torch.__version__.split("+")[0] != "2.8.0":
    raise SystemExit("Policy requires Torch 2.8.0")
if version("flash-attn").split(".")[0] != "2":
    raise SystemExit("Policy requires FlashAttention 2")
if (not all(callable(getattr(PolicyServer, name, None)) for name in ("start", "stop", "serve_forever"))
        or not all(hasattr(MessageType, name) for name in ("PREPARE_CASE", "TRIAL_END"))):
    raise SystemExit("XPolicyLab lacks the required policy server API")
print(f"[libero-plus] Policy Torch {torch.__version__}; FlashAttention {version('flash-attn')}")
PYTHON

PYTHONPATH="$(realpath -- "$LIBERO_PLUS_ROOT"):$(dirname -- "$(realpath -- "$XPOLICYLAB_ROOT")"):$(realpath -- "$XPOLICYLAB_ROOT")" \
    MUJOCO_GL=disable "$SIM_PYTHON" -P - "$mode" "$LIBERO_PLUS_ROOT" <<'PYTHON' >&2
from importlib.machinery import PathFinder
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path
import sys

import bddl.parsing, cv2, gym, mujoco, numpy, robosuite, skimage, torch
from client_server.ws import WsModelClient
from wand.image import Image

outer = find_spec("libero")
inner = outer and PathFinder.find_spec("libero.libero", outer.submodule_search_locations)
if not inner or Path(inner.origin or "").resolve() != Path(sys.argv[2]).resolve() / "libero/libero/__init__.py":
    raise SystemExit("Another LIBERO installation shadows the verified simulator checkout")
expected = {"mujoco": "3.3.2", "robosuite": "1.4.0", "bddl": "3.6.0", "numpy": "1.26.4"}
if sys.argv[1] == "public":
    expected["torch"] = "2.7.0"
for package, required in expected.items():
    observed = version(package).split("+")[0]
    if observed != required:
        raise SystemExit(f"Simulator requires {package} {required}; found {observed}")
if tuple(map(int, torch.__version__.split("+")[0].split(".")[:2])) < (2, 6):
    raise SystemExit("Simulator requires Torch 2.6 or newer")
if not callable(getattr(WsModelClient, "call", None)):
    raise SystemExit("XPolicyLab lacks the required policy client API")
print(f"[libero-plus] Simulator Torch {torch.__version__}; MuJoCo {mujoco.__version__}; NumPy {numpy.__version__}", file=sys.stderr)
PYTHON

policy_assets=$(PYTHONPATH="$project/src" "$POLICY_PYTHON" -P - "$offline" <<'PYTHON'
import json
import os
from pathlib import Path
import sys

from origin_0 import download
from origin_0.asset_layout import LIBERO_PLUS, WEIGHTS, inference_dir

keys = {
    WEIGHTS[LIBERO_PLUS],
    f"{inference_dir(LIBERO_PLUS)}/stats/eef.json",
    "shared/umt5/google/umt5-xxl/tokenizer.json",
    "shared/umt5/models_t5_umt5-xxl-enc-bf16.pth",
}
try:
    entries = download.entries(download.HERE / "assets.sha256", "libero_plus")
    if dict(entries).keys() != keys:
        raise ValueError("Unexpected LIBERO-Plus policy asset manifest")
    offline = sys.argv[1] == "1" or os.getenv("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes", "on"}
    size = download.prepare(Path(os.environ["ORIGIN_0_ASSETS"]), entries, offline=offline)
except (OSError, ValueError) as exc:
    raise SystemExit(str(exc)) from exc
print(f"[libero-plus] Verified four policy assets ({size} bytes).", file=sys.stderr)
print(json.dumps({"sha256": dict(entries), "policy_upstream": download.LIBERO_PLUS_ASSETS,
                  "umt5_upstream": download.WAN_UMT5}))
PYTHON
)

PYTHONPATH="$policy_path" "$POLICY_PYTHON" -P - "$project/policy/ORIGIN_0" "$(realpath -- "$XPOLICYLAB_ROOT")" <<'PYTHON' >&2
from pathlib import Path
import shutil
import sys
import tempfile

src, root = map(Path, sys.argv[1:])
dest = root / "policy/ORIGIN_0"
selected = {p.name: p for p in src.iterdir() if p.is_file() and p.suffix in (".py", ".yml")}
if not {"__init__.py", "model.py", "deploy_libero_plus.yml"} <= selected.keys():
    raise SystemExit("Incomplete ORIGIN-0 adapter source")
if dest.is_symlink() or dest.parent.is_symlink():
    raise SystemExit("Refusing a linked adapter path")
if not dest.exists():
    with tempfile.TemporaryDirectory(prefix=".adapter-", dir=dest.parent) as tmp:
        stage = Path(tmp) / dest.name
        stage.mkdir()
        for name, source in selected.items():
            shutil.copyfile(source, stage / name)
        if dest.exists() or dest.is_symlink():
            raise SystemExit("Adapter appeared during installation")
        stage.rename(dest)
else:
    if not dest.is_dir():
        raise SystemExit("Adapter path is not a directory")
    for name, source in selected.items():
        target = dest / name
        if target.is_symlink() or not target.is_file() or target.read_bytes() != source.read_bytes():
            raise SystemExit(f"Existing adapter differs: {name}; use a clean checkout")
from XPolicyLab.policy.ORIGIN_0.model import Model

print("[libero-plus] ORIGIN-0 adapter import verified.", file=sys.stderr)
PYTHON

printf '%s\n%s\n%s\n%s\n' "$policy_assets" "$policy_runtime" "$sim_runtime" "$provenance" | "$POLICY_PYTHON" -c '
import json
import sys
policy_assets, policy_runtime, sim_runtime = (json.loads(sys.stdin.readline()) for _ in range(3))
record = json.load(sys.stdin)
record["policy_assets"] = policy_assets
record["runtime"] = {"policy": policy_runtime, "simulator": sim_runtime}
print(json.dumps(record, indent=2, sort_keys=True))
'
