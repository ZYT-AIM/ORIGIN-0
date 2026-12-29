"""Offline tests for separate policy and shared text downloads."""
import hashlib
import io
import os
import tempfile
import unittest
import zipfile
from urllib.request import Request
from pathlib import Path
from unittest.mock import patch

from origin_0 import download as dl


def sha(data):
    return hashlib.sha256(data).hexdigest()


class PublicAssets(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.root = self.base / "my assets"
        self.archive = self.base / dl.ARCHIVE
        self.policy = dl.inference_dir() + "/" + "Robotwin_posttrain.pt"
        self.cotrain = "shared/pretrained/Cotrain_pretrain.pt"
        self.encoder = dl.UMT5 + "/models_t5_umt5-xxl-enc-bf16.pth"
        self.tokenizer = dl.UMT5 + "/google/umt5-xxl/tokenizer.json"
        self.data = {self.policy: b"model", self.encoder: b"encoder", self.tokenizer: b"tokens",
                     self.cotrain: b"shared model"}
        self.files = [(k, sha(v)) for k, v in self.data.items()]
        with zipfile.ZipFile(self.archive, "w") as z:
            z.writestr("assets/" + self.policy, b"model")
            z.writestr("assets/" + self.cotrain, b"shared model")
        self.pin = patch.object(dl, "ARCHIVE_SHA256", sha(self.archive.read_bytes()))
        self.pin.start()
        self.addCleanup(self.pin.stop)

    def test_default_cli_downloads_both_hugging_face_releases(self):
        keys = [key for key, _ in dl.entries(dl.HERE / "assets.sha256", "online")]
        origin = "https://huggingface.co/ZYT-AI/ORIGIN-0/resolve/13c9c1d0f0297b627563c0590bee55908af4d345"
        wan = "https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B/resolve/921dbaf3f1674a56f47e83fb80a34bac8a8f203e"
        urls = {}
        for key in keys:
            url = (wan + "/" + key.removeprefix("shared/umt5/") if key.startswith("shared/umt5/")
                   else origin + "/" + key)
            urls[url] = key.encode()
        self.assertEqual(sum(url.startswith(origin) for url in urls), 8)
        self.assertEqual(sum(url.startswith(wan) for url in urls), 2)
        (self.base / "assets.sha256").write_text("".join(
            f"{sha(key.encode())}  {key}\n" for key in keys
        ))
        with (patch.dict(os.environ, {"ORIGIN_0_ASSETS": str(self.root)}, clear=True),
              patch("sys.argv", ["origin-download"]),
              patch.object(dl, "HERE", self.base),
              patch.object(dl, "ARCHIVE", str(self.archive)),
              patch.object(dl, "urlopen", side_effect=lambda url, timeout: io.BytesIO(urls[url])) as get):
            dl.main()
            self.assertCountEqual([c.args[0] for c in get.call_args_list], urls.keys())
            for key in keys:
                self.assertEqual((self.root / key).read_bytes(), key.encode())
            get.reset_mock()
            dl.main()
            get.assert_not_called()
            (self.root / self.cotrain).unlink()
            dl.main()
            get.assert_called_once_with(origin + "/" + self.cotrain, timeout=120)

    def test_default_offline_missing_policy_never_connects(self):
        with (patch.dict(os.environ, clear=True), patch.object(dl, "urlopen") as get,
              patch.object(dl, "ARCHIVE", str(self.base / "missing.zip"))):
            with self.assertRaises(FileNotFoundError):
                dl.prepare(self.root, self.files, offline=True)
            get.assert_not_called()

    def test_offline_auto_detects_local_archive(self):
        with (patch.dict(os.environ, clear=True), patch.object(dl, "urlopen") as get,
              patch.object(dl, "ARCHIVE", str(self.archive))):
            files = [entry for entry in self.files if not entry[0].startswith("shared/umt5/")]
            dl.prepare(self.root, files, offline=True)
            self.assertEqual((self.root / self.cotrain).read_bytes(), b"shared model")
            get.assert_not_called()

    def test_env_archive_and_explicit_mirror(self):
        mirror = self.base / "mirror"
        for key, data in self.data.items():
            path = mirror / key
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        with (patch.dict(os.environ, {"ORIGIN_0_ROBOTWIN_ZIP": str(self.archive)}),
              patch.object(dl, "urlopen") as get):
            dl.prepare(self.root, self.files, umt5_source=str(mirror / dl.UMT5), offline=True)
            self.assertEqual((self.root / self.cotrain).read_bytes(), b"shared model")
            os.environ["ORIGIN_0_ROBOTWIN_ZIP"] = "missing.zip"
            dl.prepare(self.base / "another", self.files, source=str(mirror), offline=True)
            get.assert_not_called()

    def test_https_then_offline_reuse(self):
        archive = "https://example.org/" + dl.ARCHIVE
        urls = {archive: self.archive.read_bytes(),
                dl.WAN_UMT5 + "/models_t5_umt5-xxl-enc-bf16.pth": b"encoder",
                dl.WAN_UMT5 + "/google/umt5-xxl/tokenizer.json": b"tokens"}
        with patch.object(dl, "urlopen", side_effect=lambda url, timeout: io.BytesIO(urls[url])) as get:
            total = dl.prepare(self.root, self.files, archive=archive)
            self.assertEqual(total, sum(map(len, self.data.values())))
            self.assertCountEqual([c.args[0] for c in get.call_args_list], list(urls))
            get.reset_mock()
            self.assertEqual(dl.prepare(self.root, self.files, offline=True), total)
            get.assert_not_called()
            (self.root / self.tokenizer).unlink()
            dl.prepare(self.root, self.files)
            get.assert_called_once_with(dl.WAN_UMT5 + "/google/umt5-xxl/tokenizer.json", timeout=120)

    def test_local_archive_and_text_mirror(self):
        mirror = self.base / "offline"
        for key, data in self.data.items():
            if key.startswith(dl.UMT5):
                dest = mirror / key.removeprefix(dl.UMT5 + "/")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
        with patch.object(dl, "urlopen") as get:
            dl.prepare(self.root, self.files, archive=str(self.archive),
                       umt5_source=str(mirror), offline=True)
            get.assert_not_called()
        for key, data in self.data.items():
            self.assertEqual((self.root / key).read_bytes(), data)

    def test_restore_missing_shared_checkpoint_from_archive(self):
        for key, data in self.data.items():
            if key != self.cotrain:
                path = self.root / key
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(data)
        with patch.object(dl, "urlopen") as get:
            dl.prepare(self.root, self.files, archive=str(self.archive), offline=True)
            get.assert_not_called()
        self.assertEqual((self.root / self.cotrain).read_bytes(), b"shared model")
        self.assertFalse((self.root / dl.inference_dir() / "Cotrain_pretrain.pt").exists())

    def test_full_mirror_remains_offline(self):
        mirror = self.base / "mirror"
        for key, data in self.data.items():
            dest = mirror / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
        with patch.object(dl, "urlopen") as get:
            dl.prepare(self.root, self.files, source=str(mirror), offline=True)
            get.assert_not_called()

    def test_invalid_archive_or_member_rejected(self):
        with zipfile.ZipFile(self.archive, "a") as z:
            z.writestr("assets/../escape", b"unsafe")
        with patch.object(dl, "urlopen") as get:
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                dl.prepare(self.root, self.files, archive=str(self.archive))
            with patch.object(dl, "ARCHIVE_SHA256", sha(self.archive.read_bytes())):
                with self.assertRaisesRegex(ValueError, "contents"):
                    dl.prepare(self.root, self.files, archive=str(self.archive))
            get.assert_not_called()
        self.assertFalse(self.root.exists())

    def test_offline_and_wrong_scheme(self):
        with patch.object(dl, "urlopen") as get:
            with self.assertRaises(FileNotFoundError):
                dl.prepare(self.root, self.files, archive="https://example.org/a", offline=True)
            with self.assertRaises(FileNotFoundError):
                dl.prepare(self.root, self.files[1:], offline=True)
            with self.assertRaises(ValueError):
                dl.prepare(self.root, self.files, archive="http://example.org/a")
            get.assert_not_called()

    def test_redirect_policy(self):
        req = Request("https://example.org/model")
        handler = dl.HTTPSRedirect()
        for url in ("http://example.org/a", "ftp://example.org/a", "https://user@example.org/a"):
            with self.assertRaisesRegex(ValueError, "redirect"):
                handler.redirect_request(req, None, 302, "Found", {}, url)
        signed = "https://cdn.example.org/model?signature=abc"
        self.assertEqual(handler.redirect_request(req, None, 302, "Found", {}, signed).full_url, signed)

    def test_unlisted_asset_does_not_start_download(self):
        extra = ("other/unlisted", sha(b""))
        with patch.object(dl, "urlopen") as get, self.assertRaisesRegex(ValueError, "Unexpected asset"):
            dl.prepare(self.root, self.files + [extra], archive="https://example.org/a")
        get.assert_not_called()

    def test_no_silent_replacement(self):
        with patch.object(dl, "urlopen", return_value=io.BytesIO(b"wrong")):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                dl.prepare(self.root, self.files[1:2])
        path = self.root / self.encoder
        self.assertFalse(path.exists())
        self.assertEqual(list(path.parent.iterdir()), [])
        path.write_bytes(b"existing")
        with patch.object(dl, "urlopen") as get, self.assertRaisesRegex(ValueError, "kept unchanged"):
            dl.prepare(self.root, self.files, archive=str(self.archive))
        get.assert_not_called()
        self.assertEqual(path.read_bytes(), b"existing")
