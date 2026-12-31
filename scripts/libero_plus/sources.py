import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import tempfile
import zipfile


LIBERO_URL = "https://github.com/sylvestf/LIBERO-plus.git"
LIBERO_PIN = "73a9d04"
XPL_URL = "https://github.com/XPolicyLab/XPolicyLab.git"
XPL_PIN = "4973a1a674081d36e87e2840e10fa335c0a0fe4c"
ASSETS_URL = "https://huggingface.co/datasets/Sylvest/LIBERO-plus/resolve/main/assets.zip"
ASSETS_ZIP = "96764a4bfbdaea98d4411598caeab235458318fe0f549611b93d1a323027b3cf"
ASSETS_TREE = (448799, "d871d0bebd976cb261feb4b27a70d97fb75db4a853c0e72b0a4a0ce64aa8c323")
PACKAGE = "libero/libero"
CATALOG = {
    "benchmark/libero_suite_task_map.py": "41640d2f542169b400be7e94249e3b1f862e7500745dc318bab49b19576b31ac",
    "benchmark/task_classification.json": "faa87cce3e3ba434da01df7c77523a391b5f2912e4774330b0aa1be5f6a999e6",
}
LIBERO_TREES = {
    "simulator_source": (63, "91a7413675d9aad8c422cc589bcbfcf1b798aa1896c4f68a40bdd74bd8f697e0"),
    "bddl_files": (16438, "a36f26adac619a1977ac2239501f0fbc0984f8e9b34708bdf0937ca883546e6f"),
    "init_files": (4320, "beed197d7e7ef823cb087c3169482f6e77ef2e06fec217c69c386d2eece25400"),
}
WRAPPER = "envs/env_wrapper.py"
WRAPPER_ORIGINAL = "e8f4981f2226130ac8559c77f06123c0ddc79ca67a4a3792317f5b864dc073b7"
WRAPPER_FAST_NOISE = "28d07caacf8873c0cb1766fa3ad5a5867f3a959d6f466f05c628e04497ec4fcd"
XPL_TREE = (27, "b1faecf02d851b3a8123a8e9bbd069b65ee25a04b8732658c182cd17a4cad669")
XPL_REQUIRED = ("__init__.py", "setup_policy_server.py", "model_template.py", "policy/__init__.py",
                "client_server/ws/model_client.py", "client_server/ws/model_server.py",
                "client_server/ws/protocol/client.py", "utils/process_data.py")
MODES = ("public", "offline-snapshot")


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def tree_record(files, expected=None, label="tree"):
    digest = hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    actual = (len(files), digest)
    if expected is not None and actual != expected:
        raise ValueError(f"{label} does not match its content lock: expected {expected}, found {actual}")
    return {"files": actual[0], "sha256": actual[1]}


def tree_files(root, skip=None):
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f"Expected a real directory: {root.name}")
    result = {}

    def visit(folder, prefix):
        with os.scandir(folder) as entries:
            for entry in entries:
                key = prefix + entry.name
                if skip and skip(key, entry.name):
                    continue
                if entry.is_symlink():
                    raise ValueError(f"Unexpected symlink: {key}")
                if entry.is_dir(follow_symlinks=False):
                    visit(entry.path, key + "/")
                elif entry.is_file(follow_symlinks=False):
                    result[key] = sha256(Path(entry.path))
                else:
                    raise ValueError(f"Not a regular file: {key}")

    visit(root, "")
    return result


def generated(_key, name):
    return name in {"__pycache__", ".DS_Store"} or name.endswith(".pyc")


def git(root, *args):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1",
               GIT_TERMINAL_PROMPT="0")
    return subprocess.run(["git", "-C", str(root), *args], env=env, check=True,
                          capture_output=True, text=True).stdout.strip()


def revision(root, url, pin, allow_prefix=False):
    try:
        if Path(git(root, "rev-parse", "--show-toplevel")).resolve() != root:
            raise ValueError("Expected the root of a standalone Git checkout")
        origin = git(root, "config", "--local", "--get", "remote.origin.url").rstrip("/")
        if origin.removesuffix(".git").lower() != url.removesuffix(".git").lower():
            raise ValueError(f"Expected public HTTPS origin {url}")
        actual = git(root, "rev-parse", "HEAD^{commit}")
        matches = actual.startswith(pin) if allow_prefix else actual == pin
        if not re.fullmatch(r"[a-f0-9]{40}", actual) or not matches:
            raise ValueError(f"Expected revision {pin}, found {actual}")
        if git(root, "status", "--porcelain", "--untracked-files=no", "--ignore-submodules=none"):
            raise ValueError("Tracked or submodule changes in pinned checkout")
        return actual
    except subprocess.CalledProcessError as exc:
        raise ValueError("Cannot read pinned Git checkout") from exc


def xpl_runtime(root):
    files = {}
    for name in XPL_REQUIRED:
        path = root / name
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"Missing or linked XPolicyLab runtime file: {name}")
        if name.count("/") == 0 or name == "policy/__init__.py":
            files[name] = sha256(path)
    for name in ("client_server", "utils"):
        files.update({f"{name}/{k}": v for k, v in tree_files(root / name, generated).items()
                      if k.endswith(".py")})
    return files


def verify_code(libero_root, xpl_root, mode):
    if mode not in MODES:
        raise ValueError(f"Unknown source mode: {mode}")
    libero_root, xpl_root = (Path(root).expanduser().resolve(strict=True) for root in (libero_root, xpl_root))
    if xpl_root.name != "XPolicyLab":
        raise ValueError("XPOLICYLAB_ROOT must be a directory named XPolicyLab for Python imports")
    public = mode == "public"
    if public:
        libero_commit = revision(libero_root, LIBERO_URL, LIBERO_PIN, allow_prefix=True)
        xpl_commit = revision(xpl_root, XPL_URL, XPL_PIN)
    else:
        libero_commit = xpl_commit = None
    package = libero_root / PACKAGE
    if (libero_root / "libero").is_symlink() or (libero_root / "libero/__init__.py").exists():
        raise ValueError("Expected the upstream LIBERO-Plus namespace layout")
    files = tree_files(package, lambda key, name: key == "assets" or generated(key, name))
    for name, expected in CATALOG.items():
        if files.get(name) != expected:
            raise ValueError(f"LIBERO-Plus catalog SHA-256 mismatch: {name}")
    bddl = {k: files.pop(k) for k in list(files) if k.startswith("bddl_files/")}
    init = {k: files.pop(k) for k in list(files) if k.startswith("init_files/")}
    wrapper = files.get(WRAPPER)
    equivalent = {}
    normalized = files.copy()
    if not public and wrapper == WRAPPER_FAST_NOISE:
        if os.environ.get("LIBERO_PLUS_FAST_NOISE") == "1":
            raise ValueError("Disable LIBERO_PLUS_FAST_NOISE for the offline reference snapshot")
        normalized[WRAPPER] = WRAPPER_ORIGINAL
        equivalent[WRAPPER] = {"sha256": wrapper, "reference_sha256": WRAPPER_ORIGINAL,
                               "condition": "LIBERO_PLUS_FAST_NOISE disabled"}
    tree_record(normalized, LIBERO_TREES["simulator_source"], "LIBERO-Plus simulator source")
    xpl_files = xpl_runtime(xpl_root)
    if public:
        allowed = set(git(xpl_root, "ls-files", "-z").split("\0"))
        if not xpl_files.keys() <= allowed:
            raise ValueError("Untracked XPolicyLab transport modules in pinned checkout")
    xpl = tree_record(xpl_files, None if public else XPL_TREE, "XPolicyLab runtime")
    return {
        "schema_version": 1,
        "source_mode": mode,
        "libero_plus": {"upstream": LIBERO_URL, "reference_pin": LIBERO_PIN,
                        "git_commit": libero_commit, "catalog_sha256": CATALOG.copy(),
                        "content_reference": "vendored benchmark snapshot",
                        "simulator_source": tree_record(files), "known_divergences": equivalent,
                        "bddl_files": tree_record(bddl, LIBERO_TREES["bddl_files"], "LIBERO-Plus BDDL"),
                        "init_files": tree_record(init, LIBERO_TREES["init_files"], "LIBERO-Plus init states")},
        "xpolicylab": {"upstream": XPL_URL, "reference_pin": XPL_PIN, "git_commit": xpl_commit,
                       "runtime": xpl, "matches_offline_reference": (xpl["files"], xpl["sha256"]) == XPL_TREE},
    }


def verify_sim_assets(libero_root, mode):
    path = Path(libero_root) / PACKAGE / "assets"
    if mode == "public" and path.is_symlink():
        raise ValueError("Public mode requires a real simulator assets directory")
    files = tree_files(path.resolve(strict=True), lambda key, name: key == "assets.zip" or name == ".DS_Store")
    return {"upstream_archive": ASSETS_URL, "reference_archive_sha256": ASSETS_ZIP,
            "content_reference": "benchmark archive snapshot",
            "extracted": tree_record(files, ASSETS_TREE, "LIBERO-Plus simulator assets")}


def verify_sources(libero_root, xpl_root, *, mode=None):
    mode = mode or os.environ.get("LIBERO_PLUS_SOURCE_MODE", "public")
    record = verify_code(libero_root, xpl_root, mode)
    record["libero_plus"]["assets"] = verify_sim_assets(Path(libero_root).expanduser().resolve(strict=True), mode)
    return record


def install_sim_assets(libero_root, archive):
    dest = Path(libero_root) / PACKAGE / "assets"
    if dest.exists() or dest.is_symlink():
        raise ValueError("Refusing to replace an existing simulator assets directory")
    if sha256(archive) != ASSETS_ZIP:
        raise ValueError("Public LIBERO-Plus assets.zip does not match the reference SHA-256")
    with zipfile.ZipFile(archive) as zf, tempfile.TemporaryDirectory(prefix=".assets-", dir=dest.parent) as tmp:
        stage = Path(tmp) / "assets"
        stage.mkdir()
        files = {}
        prefix = None
        for info in zf.infolist():
            path = PurePosixPath(info.filename)
            kind = stat.S_IFMT(info.external_attr >> 16)
            if (path.is_absolute() or ".." in path.parts or "\\" in info.filename
                    or kind not in (0, stat.S_IFREG, stat.S_IFDIR)):
                raise ValueError("Unsafe simulator archive member")
            if info.is_dir():
                continue
            base, sep, key = path.as_posix().partition("/assets/")
            if not sep or not key or (prefix is not None and prefix != base) or key in files:
                raise ValueError("Unexpected simulator archive layout")
            prefix = base
            out = stage / key
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, out.open("xb") as dst:
                shutil.copyfileobj(src, dst)
            files[key] = sha256(out)
        tree_record(files, ASSETS_TREE, "LIBERO-Plus simulator assets")
        if dest.exists() or dest.is_symlink():
            raise ValueError("Simulator assets appeared during extraction")
        stage.rename(dest)


def main():
    parser = argparse.ArgumentParser(description="Verify LIBERO-Plus and XPolicyLab provenance without importing either.")
    parser.add_argument("--libero-root", default=os.environ.get("LIBERO_PLUS_ROOT"))
    parser.add_argument("--xpolicylab-root", default=os.environ.get("XPOLICYLAB_ROOT"))
    parser.add_argument("--mode", choices=MODES, default=os.environ.get("LIBERO_PLUS_SOURCE_MODE", "public"))
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--code-only", action="store_true", help="Verify source and task data before installing simulator assets.")
    action.add_argument("--install-sim-assets", type=Path, metavar="ZIP",
                        help="Extract only a reference SHA-256 matching simulator archive into a new directory.")
    args = parser.parse_args()
    if not args.libero_root or not args.xpolicylab_root:
        parser.error("Set LIBERO_PLUS_ROOT and XPOLICYLAB_ROOT or pass both roots")
    try:
        if args.install_sim_assets:
            install_sim_assets(args.libero_root, args.install_sim_assets)
        else:
            verify = verify_code if args.code_only else verify_sources
            print(json.dumps(verify(args.libero_root, args.xpolicylab_root, mode=args.mode), indent=2, sort_keys=True))
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
