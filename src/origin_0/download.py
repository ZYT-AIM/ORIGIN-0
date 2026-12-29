"""Download ORIGIN-0 inference assets and UMT5 from Hugging Face, or verify them offline."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path, PurePosixPath
import re
import tempfile
import zipfile
from urllib.parse import quote, urlsplit
from urllib.request import HTTPRedirectHandler, build_opener

from .asset_layout import BENCHMARK, PRETRAINED, UMT5, inference_dir

ORIGIN_ASSETS = (
    "https://huggingface.co/ZYT-AI/ORIGIN-0/resolve/"
    "13c9c1d0f0297b627563c0590bee55908af4d345"
)
WAN_UMT5 = (
    "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/resolve/"
    "921dbaf3f1674a56f47e83fb80a34bac8a8f203e"
)
ARCHIVE = "Robotwin_posttrain.zip"
ARCHIVE_SHA256 = "389eafd2b22648e156ceb1d8ff672d6d62b6b0e9aa47499869d4c7db8e628406"
HERE = Path(__file__).resolve().parent
ARCHIVE_PREFIXES = (inference_dir() + "/", PRETRAINED + "/")
ONLINE = ARCHIVE_PREFIXES + (UMT5 + "/",)
GROUPS = {
    "online": ONLINE,
    "umt5": (UMT5 + "/",),
}


def entries(manifest, group):
    prefixes = GROUPS[group]
    files = {}
    for line in manifest.read_text(encoding="utf8").splitlines():
        digest, key = line.split("  ", 1)
        path = PurePosixPath(key)
        if (not re.fullmatch("[a-f0-9]{64}", digest) or not key or not path.name
                or path.is_absolute() or path.as_posix() != key or ".." in path.parts
                or "\\" in key or ":" in key or key in files):
            raise ValueError(f"Invalid or duplicate asset entry {key!r}")
        files[key] = digest
    selected = [(name, h) for name, h in files.items() if name.startswith(prefixes)]
    if not selected:
        raise ValueError("No assets in selected group")
    return selected


class HTTPSRedirect(HTTPRedirectHandler):
    """Allow signed HTTPS redirects from model hosting services."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urlsplit(newurl)
        if target.scheme != "https" or not target.hostname or target.username is not None:
            raise ValueError("Refusing non-HTTPS or credential-bearing redirect")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def urlopen(url, *, timeout):
    return build_opener(HTTPSRedirect()).open(url, timeout=timeout)


def check_url(url):
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.query or parsed.fragment
            or parsed.username is not None):
        raise ValueError("Use an HTTPS URL without credentials or query parameters")


def open_source(source, key):
    if source.startswith("https://"):
        check_url(source)
        return urlopen(source.rstrip("/") + "/" + quote(key), timeout=120)
    if "://" in source:
        raise ValueError("Use a local mirror or HTTPS")
    return (Path(source) / key).open("rb")


def digest(stream, dst=None):
    h = hashlib.sha256()
    for block in iter(lambda: stream.read(4 << 20), b""):
        h.update(block)
        if dst is not None:
            dst.write(block)
    return h.hexdigest()


@dataclass(frozen=True)
class TextSource:
    root: str


@contextmanager
def policy_archive(location, keys):
    """Verify the entire package before streaming whitelisted files into the installer."""
    remote = "://" in location
    if remote:
        check_url(location)
    with (tempfile.TemporaryFile() if remote else Path(location).expanduser().open("rb")) as f:
        if remote:
            with urlopen(location, timeout=120) as response:
                checksum = digest(response, f)
        else:
            checksum = digest(f)
        if checksum != ARCHIVE_SHA256:
            raise ValueError(f"Wrong SHA-256 for {ARCHIVE}")
        f.seek(0)
        with zipfile.ZipFile(f) as archive:
            expected = {"assets/" + key for key in keys}
            if len(archive.infolist()) != len(expected) or set(archive.namelist()) != expected:
                raise ValueError("Unexpected RoboTwin archive contents")
            yield archive


@contextmanager
def asset_source(source, key):
    """Open one member from a verified archive, text source or full mirror."""
    if isinstance(source, zipfile.ZipFile):
        with source.open("assets/" + key) as stream:
            yield stream
        return
    if isinstance(source, TextSource):
        if not key.startswith(UMT5 + "/"):
            raise ValueError("Unexpected text asset")
        with open_source(source.root, key.removeprefix(UMT5 + "/")) as stream:
            yield stream
        return
    with open_source(source, key) as stream:
        yield stream


def install(root, entry, source=None):
    key, expected = entry
    out = root / key
    if root.is_symlink() or out.resolve() != root.absolute() / key or out.is_symlink():
        raise ValueError(f"Unsafe destination {key}")
    if out.exists():
        if not out.is_file():
            raise ValueError(f"Not a file {key}")
        with out.open("rb") as stream:
            if digest(stream) != expected:
                raise ValueError(f"Existing file has wrong SHA-256, kept unchanged: {key}")
    elif not source:
        raise FileNotFoundError(f"Missing {key}. Supply --source to fetch missing files.")
    else:
        out.parent.mkdir(parents=True, exist_ok=True)
        with asset_source(source, key) as stream:
            with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as tmp:
                try:
                    if digest(stream, tmp) != expected:
                        raise ValueError(f"Source SHA-256 mismatch: {key}")
                    tmp.flush()
                    os.fsync(tmp.fileno())
                    os.link(tmp.name, out)
                finally:
                    Path(tmp.name).unlink(missing_ok=True)
    return out.stat().st_size


def prepare(root, files, *, source=None, archive=None, umt5_source=None,
            offline=False, workers=4):
    """Verify existing files first. An explicit full mirror takes precedence over defaults."""
    if any(not key.startswith(ONLINE) for key, _ in files):
        raise ValueError("Unexpected asset outside the inference manifest")
    pending = []
    existing = []
    for entry in files:
        path = root / entry[0]
        (existing if path.exists() or path.is_symlink() else pending).append(entry)
    policy = [e for e in pending if e[0].startswith(ARCHIVE_PREFIXES)]
    other = [e for e in pending if not e[0].startswith(ARCHIVE_PREFIXES)]
    with ThreadPoolExecutor(workers) as pool:
        total = sum(pool.map(lambda e: install(root, e), existing))
        if not pending:
            return total

        def fetch(entry):
            origin = source or ORIGIN_ASSETS
            if entry[0].startswith(UMT5 + "/") and (umt5_source or not source):
                origin = TextSource(umt5_source or WAN_UMT5)
            location = origin.root if isinstance(origin, TextSource) else origin
            if offline and location and "://" in location:
                raise FileNotFoundError(f"Offline mode: missing {entry[0]}")
            return install(root, entry, origin)

        location = archive or os.getenv("ORIGIN_0_ROBOTWIN_ZIP")
        if offline and not location and not source and Path(ARCHIVE).is_file():
            location = ARCHIVE
        if policy and location and not source:
            if offline and "://" in location:
                raise FileNotFoundError("Offline mode requires a local RoboTwin ZIP")
            if "://" not in location and not Path(location).expanduser().is_file():
                raise FileNotFoundError(f"Archive not found: {location}")
            keys = [k for k, _ in files if k.startswith(ARCHIVE_PREFIXES)]
            with policy_archive(location, keys) as package:
                for entry in policy:
                    total += install(root, entry, package)
        else:
            total += sum(pool.map(fetch, policy))
        return total + sum(pool.map(fetch, other))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--source", help="Local directory or HTTPS base containing the full assets tree")
    sources.add_argument("--archive", help=f"Local path or direct HTTPS URL for {ARCHIVE}")
    parser.add_argument("--umt5-source", help="Local directory or HTTPS base containing the UMT5 files")
    parser.add_argument("--offline", action="store_true", help="Use only local files and local sources")
    parser.add_argument("--group", choices=GROUPS)
    parser.add_argument("--benchmark", choices=[BENCHMARK])
    parser.add_argument("--stage", choices=["inference"])
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=4)
    args = parser.parse_args()
    try:
        group = args.group or "online"
        if args.archive and group != "online":
            parser.error("--archive is for online RoboTwin inference")
        files = entries(HERE / "assets.sha256", group)
        root = Path(os.environ.get("ORIGIN_0_ASSETS") or "assets").expanduser().absolute()
        offline = args.offline or os.getenv("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes", "on")
        total = prepare(root, files, source=args.source,
                        archive=args.archive,
                        umt5_source=args.umt5_source, offline=offline, workers=args.workers)
    except (ValueError, OSError, zipfile.BadZipFile) as exc:
        parser.error(str(exc))
    print(f"Verified {group} assets: {len(files)} files, {total} bytes")


if __name__ == "__main__":
    main()
