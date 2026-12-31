import argparse
from ctypes.util import find_library
import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from urllib.parse import urlsplit

from catalog import load_catalog, summarize


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def path_option(args, name, variable, default=None):
    value = getattr(args, name, None) or os.environ.get(variable) or default
    if value is None:
        raise ValueError(f"Set {variable} or pass --{name.replace('_', '-')}")
    return Path(value).expanduser().resolve()


def selected_cases(catalog, tasks, shard_index, num_shards):
    if not 1 <= num_shards <= len(catalog) or not 0 <= shard_index < num_shards:
        raise ValueError("Expected 0 <= shard index < shard count <= catalog size")
    if not tasks:
        return catalog[shard_index::num_shards]
    if num_shards != 1:
        raise ValueError("Use task selection or sharding, not both")
    by_key = {f"{c['suite']}:{c['task_id']}": c for c in catalog}
    if len(tasks) != len(set(tasks)) or any(t not in by_key for t in tasks):
        raise ValueError("Expected unique suite:task_id entries in the benchmark catalog")
    return [by_key[t] for t in tasks]


def write_json(path, data):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def read_rows(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def merge(catalog, runs, output):
    metadata = []
    rows = []
    for run in runs:
        record = json.loads((run / "run.json").read_text(encoding="utf-8"))
        cases = json.loads((run / "cases.json").read_text(encoding="utf-8"))
        values = read_rows(run / "cases.jsonl")
        if summarize(cases, values, complete=False)["overall"]["trials"] != len(cases):
            raise ValueError(f"Scheduled cases have missing results in {run}")
        local = summarize(catalog, values, complete=len(cases) == len(catalog))
        if local != json.loads((run / "summary.json").read_text(encoding="utf-8")):
            raise ValueError(f"Result mismatch in {run}")
        metadata.append({k: record[k] for k in ("sources", "policy_seed", "render", "policy_torch", "simulator")})
        rows.extend(values)
    if any(m != metadata[0] for m in metadata[1:]):
        raise ValueError("Shard source, seed, renderer, or software version mismatch")
    report = summarize(catalog, rows, complete=True)
    if output is not None:
        write_json(output, report)
    print(json.dumps(report, indent=2))


def wait_for_server(process, path, log):
    deadline = time.monotonic() + 600
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Policy server exited with status {process.returncode}; see {log}")
        if path.is_file():
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                time.sleep(0.2)
                continue
            endpoint = urlsplit(record["url"])
            if (record["pid"] != process.pid or endpoint.scheme != "ws"
                    or endpoint.hostname != "127.0.0.1" or not endpoint.port):
                raise RuntimeError("Unexpected policy server endpoint")
            return record
        time.sleep(0.2)
    raise TimeoutError(f"Policy server startup timed out; see {log}")


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


def simulator_main(argv):
    import importlib.metadata
    from simulator import evaluate

    parser = argparse.ArgumentParser()
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--url", required=True)
    parser.add_argument("--policy-seed", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--versions", type=Path, required=True)
    args = parser.parse_args(argv)
    versions = {name: importlib.metadata.version(name) for name in
                ("mujoco", "robosuite", "numpy", "scipy", "scikit-image", "Wand", "torch")}
    try:
        versions["opencv"] = importlib.metadata.version("opencv-python-headless")
    except importlib.metadata.PackageNotFoundError:
        versions["opencv"] = importlib.metadata.version("opencv-python")
    write_json(args.versions, versions)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    with args.results.open("x", encoding="utf-8", buffering=1) as handle:
        def result(row):
            handle.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        evaluate(cases, args.url, policy_seed=args.policy_seed, run_id=args.run_id, on_result=result)


def run(args, catalog, cases, libero_root):
    from sources import verify_sources

    if args.output is None:
        raise ValueError("--output is required to run an evaluation")
    assets = path_option(args, "assets", "ORIGIN_0_ASSETS", ROOT / "assets")
    xpl = path_option(args, "xpolicylab_root", "XPOLICYLAB_ROOT")
    sources = verify_sources(libero_root, xpl)
    output = args.output.resolve()
    output.mkdir()
    write_json(output / "cases.json", cases)
    config = output / "sim_config"
    config.mkdir()
    package = libero_root / "libero/libero"
    write_json(config / "config.yaml", {
        "benchmark_root": str(package), "bddl_files": str(package / "bddl_files"),
        "init_states": str(package / "init_files"), "assets": str(package / "assets"),
        "datasets": str(package.parent / "datasets"),
    })
    policy_python = os.environ.get("POLICY_PYTHON", sys.executable)
    sim_python = os.environ.get("SIM_PYTHON", sys.executable)
    adapter = xpl / "policy/ORIGIN_0"
    if not (adapter / "model.py").is_file():
        raise FileNotFoundError("Install the ORIGIN-0 XPolicyLab adapter first")
    for source in (ROOT / "policy/ORIGIN_0").iterdir():
        if source.is_file() and source.suffix in (".py", ".yml"):
            installed = adapter / source.name
            if not installed.is_file() or installed.read_bytes() != source.read_bytes():
                raise ValueError(f"Installed adapter differs: {source.name}")
    common = dict(os.environ, NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost",
                  PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1",
                  PYTHONDONTWRITEBYTECODE="1")
    policy_env = dict(common, PYTHONPATH=os.pathsep.join(map(str, (ROOT / "src", xpl.parent, xpl))))
    sim_env = dict(common, PYTHONPATH=os.pathsep.join(map(str, (libero_root, xpl.parent, xpl))),
                   LIBERO_CONFIG_PATH=str(config), MUJOCO_GL=args.render, PYOPENGL_PLATFORM=args.render,
                   OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", NUMEXPR_NUM_THREADS="4")
    sim_env.pop("LIBERO_PLUS_FAST_NOISE", None)
    if args.render == "osmesa":
        lib = find_library("OSMesa")
        if not lib:
            raise RuntimeError("OSMesa is not installed; install it or use --render egl")
        preload = os.pathsep.join(filter(None, (lib, common.get("LD_PRELOAD"))))
        sim_env.update(CUDA_VISIBLE_DEVICES="", LIBGL_ALWAYS_SOFTWARE="1", GALLIUM_DRIVER="llvmpipe",
                       LP_NUM_THREADS="2", LD_PRELOAD=preload)
    log = output / "policy.log"
    ready = output / "policy_ready.json"
    sim = None
    with log.open("x", encoding="utf-8") as log_handle:
        policy = subprocess.Popen([policy_python, str(HERE / "policy_server.py"), "--assets", str(assets),
                                   "--device", args.device, "--ready", str(ready)],
                                  env=policy_env, stdin=subprocess.DEVNULL, stdout=log_handle,
                                  stderr=subprocess.STDOUT)
        try:
            record = wait_for_server(policy, ready, log)
            sim = subprocess.Popen([sim_python, str(__file__), "_simulator", "--cases", str(output / "cases.json"),
                                    "--url", record["url"], "--policy-seed", str(args.policy_seed),
                                    "--run-id", "origin0-" + uuid.uuid4().hex, "--results", str(output / "cases.jsonl"),
                                    "--versions", str(output / "simulator.json")],
                                   env=sim_env, stdin=subprocess.DEVNULL)
            code = sim.wait()
            if code != 0 or policy.poll() is not None:
                raise RuntimeError(f"Evaluation process failed; simulator exit {code}; see {log}")
            values = read_rows(output / "cases.jsonl")
            if summarize(cases, values, complete=False)["overall"]["trials"] != len(cases):
                raise ValueError("Scheduled cases have missing results")
            report = summarize(catalog, values, complete=len(cases) == len(catalog))
            write_json(output / "run.json", {"sources": sources, "policy_seed": args.policy_seed,
                       "render": args.render, "policy_torch": record["torch"], "device": record["device"],
                       "simulator": json.loads((output / "simulator.json").read_text(encoding="utf-8"))})
            write_json(output / "summary.json", report)
            print(json.dumps(report, indent=2))
        finally:
            if sim is not None:
                stop(sim)
            stop(policy)


def main():
    if sys.argv[1:2] == ["_simulator"]:
        simulator_main(sys.argv[2:])
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--libero-root", type=Path)
    parser.add_argument("--xpolicylab-root", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--task", action="append", default=[])
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--policy-seed", type=int, default=0)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--render", choices=("egl", "osmesa"), default="egl")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--merge", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        if not 0 <= args.policy_seed < 2**32:
            raise ValueError("Expected an unsigned 32-bit base policy seed")
        libero = path_option(args, "libero_root", "LIBERO_PLUS_ROOT")
        catalog = load_catalog(libero)
        if args.merge:
            if args.task or args.dry_run or args.num_shards != 1 or args.shard_index != 0:
                raise ValueError("--merge cannot be combined with case selection")
            merge(catalog, args.merge, args.output)
            return
        cases = selected_cases(catalog, args.task, args.shard_index, args.num_shards)
        if args.dry_run:
            print(json.dumps({"count": len(cases), "cases": cases}, indent=2))
        else:
            run(args, catalog, cases, libero)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"LIBERO-Plus: {exc}\n")


if __name__ == "__main__":
    def interrupted(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, interrupted)
    main()
