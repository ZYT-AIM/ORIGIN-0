"""Local text embedding cache for RoboDojo inference."""

from functools import lru_cache
from pathlib import Path

import torch

from .conditioning import policy_text, text_key


class MissingEmbedding(FileNotFoundError):
    """All configured roots were present and none contained this key."""


class TextCache:
    """Ordered loose and SHARDED_V1 roots. Only an absent key is a cache miss."""

    from io import BufferedReader as _BufferedReader
    from struct import Struct as _Struct

    _LIMIT = 8 << 20
    _HEADER = _Struct("<4s2xHH4xIIIHH")
    _MEMBER = _Struct("<QQIIH")  # offset, next header, size, CRC32, flags
    _SUFFIX = ".t5_len128.wan22ti2v5b.pt"

    def __init__(self, directories):
        self.roots = tuple(Path(d) for d in directories)
        if not self.roots or not all(p.is_dir() for p in self.roots):
            raise ValueError("Expected one or more local text cache directories")
        self._sharded = tuple(self._check_layout(root) for root in self.roots)

    @classmethod
    def _check_layout(cls, root):
        import os
        import stat

        marker = root / "SHARDED_V1"
        try:
            info = os.lstat(marker)
        except FileNotFoundError:
            if any(os.path.lexists(root / f"{prefix:02x}.zip") for prefix in range(256)):
                raise ValueError(f"Missing shard marker: {marker}")
            return False
        if not stat.S_ISREG(info.st_mode) or info.st_size:
            raise ValueError(f"Expected an empty regular file: {marker}")
        for prefix in range(256):
            cls._version(root / f"{prefix:02x}.zip")
        return True

    @staticmethod
    def _version(path, info=None):
        import stat

        if info is None:
            info = path.lstat()
        if not stat.S_ISREG(info.st_mode):
            raise ValueError(f"Expected a regular text shard: {path}")
        return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns

    class _ShardReader(_BufferedReader):
        def read(self, size=-1):
            if size > TextCache._LIMIT:
                raise ValueError(f"Oversized text shard directory: {self.name}")
            return super().read(size)

    @classmethod
    def _open_shard(cls, path, version):
        import os

        def opener(name, flags):
            fd = os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)
            try:
                if cls._version(path, os.fstat(fd)) != version:
                    raise ValueError(f"Text shard changed during lookup: {path}")
                return fd
            except BaseException:
                os.close(fd)
                raise

        return cls._ShardReader(open(path, "rb", buffering=0, opener=opener))

    @classmethod
    @lru_cache(maxsize=512)
    def _index(cls, path, version):
        import re
        import stat
        import zipfile

        names = re.compile(path.stem + "[0-9a-f]{62}" + re.escape(cls._SUFFIX))
        index = {}
        with cls._open_shard(path, version) as stream, zipfile.ZipFile(stream) as archive:
            end = archive.start_dir
            for entry in sorted(archive.infolist(), key=lambda e: e.header_offset, reverse=True):
                key = entry.orig_filename
                if (not names.fullmatch(key) or entry.filename != key
                        or entry.compress_type != zipfile.ZIP_STORED or entry.flag_bits & ~0x808
                        or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
                        or entry.external_attr & 0x10
                        or not 0 < entry.file_size <= cls._LIMIT
                        or entry.compress_size != entry.file_size
                        or entry.header_offset < 0
                        or entry.header_offset + cls._HEADER.size + len(key) + entry.file_size > end):
                    raise ValueError(f"Invalid text shard member in {path}: {key!r}")
                digest = bytes.fromhex(key[:64])
                if digest in index:
                    raise ValueError(f"Duplicate text shard member in {path}: {key}")
                index[digest] = cls._MEMBER.pack(
                    entry.header_offset, end, entry.file_size, entry.CRC, entry.flag_bits
                )
                end = entry.header_offset
            if end:
                raise ValueError(f"Unexpected data before text shard members: {path}")
        return index

    @classmethod
    def _read_member(cls, path, version, key, member):
        import io
        import zlib

        offset, end, size, crc, flags = cls._MEMBER.unpack(member)
        with cls._open_shard(path, version) as stream:
            stream.seek(offset)
            header = stream.read(cls._HEADER.size)
            if len(header) != cls._HEADER.size:
                raise ValueError(f"Truncated text shard header: {path}")
            magic, bits, method, check, packed, raw, name_len, extra = cls._HEADER.unpack(header)
            if (magic != b"PK\x03\x04" or bits != flags or method != 0
                    or name_len != len(key) or stream.read(name_len) != key.encode("ascii")
                    or stream.tell() + extra + size > end):
                raise ValueError(f"Invalid text shard header: {path} / {key}")
            if not flags & 8 and (check != crc or packed not in (size, 0xffffffff)
                                  or raw not in (size, 0xffffffff)):
                raise ValueError(f"Invalid text shard header: {path} / {key}")
            stream.seek(extra, 1)
            data = stream.read(size)
        if len(data) != size or zlib.crc32(data) != crc:
            raise ValueError(f"Corrupt text shard member: {path} / {key}")
        return io.BytesIO(data)

    def _lookup(self, key):
        for directory, sharded in zip(self.roots, self._sharded):
            if sharded:
                path = directory / (key[:2] + ".zip")
                version = self._version(path)
                member = self._index(path, version).get(bytes.fromhex(key[:64]))
                if member is not None:
                    return path, version, member
                continue
            path = directory / key
            try:
                path.lstat()
            except FileNotFoundError:
                if not directory.is_dir():
                    raise
                continue
            if not path.is_file():
                raise ValueError(f"Invalid cache entry {key}")
            if path.stat().st_size > self._LIMIT:
                raise ValueError("Oversized text cache entry")
            return path, None, None
        return None

    def has(self, instruction):
        return self._lookup(text_key(instruction)) is not None

    def read(self, instruction):
        return self.read_digest(text_key(instruction).split(".")[0])

    def read_digest(self, digest):
        if (not isinstance(digest, str) or len(digest) != 64
                or not set(digest) <= set("0123456789abcdef")):
            raise ValueError("Invalid text cache digest")
        key = digest + self._SUFFIX
        location = self._lookup(key)
        if location is None:
            raise MissingEmbedding(f"Missing instruction embedding {key}")
        return self._load(key, *location)

    @lru_cache(maxsize=16)
    def _load(self, key, path, version, member):
        source = path if member is None else self._read_member(path, version, key, member)
        payload = torch.load(source, map_location="cpu", weights_only=True)
        context, mask = payload["context"], payload["mask"]
        return policy_text(context, mask)

    read_digest.cache_clear = _load.cache_clear
