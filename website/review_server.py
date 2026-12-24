"""本地预览 + 批注服务。

用法（在 website 目录下）：
    python review_server.py            # 默认端口 8000
    python review_server.py 8080       # 指定端口
然后打开 http://localhost:8000/?review=1

只监听 127.0.0.1。批注保存在 comments.json，批注截图保存在 comments/ 目录。
"""

import base64
import json
import os
import re
import sys
import threading
import uuid
from datetime import datetime
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
COMMENTS_FILE = ROOT / "comments.json"
IMAGE_DIR = ROOT / "comments"
MAX_BODY = 12 * 1024 * 1024          # 含截图
MAX_META = 32 * 1024                 # 除截图外的字段总大小
ALLOWED_KEYS = {"kind", "section", "comment", "anchor", "size", "page", "context"}
KINDS = {"point", "rect", "text"}
PNG_PREFIX = "data:image/png;base64,"
_lock = threading.Lock()


def load_comments():
    if not COMMENTS_FILE.exists():
        return []
    try:
        return json.loads(COMMENTS_FILE.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []


def save_comments(items):
    tmp = COMMENTS_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(COMMENTS_FILE)


def save_image(cid, data_url):
    """把 data URL 存成 comments/<id>.png，返回相对路径；非法则返回 None。"""
    if not isinstance(data_url, str) or not data_url.startswith(PNG_PREFIX):
        return None
    try:
        raw = base64.b64decode(data_url[len(PNG_PREFIX):], validate=True)
    except ValueError:
        return None
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return None
    IMAGE_DIR.mkdir(exist_ok=True)
    (IMAGE_DIR / f"{cid}.png").write_bytes(raw)
    return f"comments/{cid}.png"


class Handler(SimpleHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("Accept-Ranges", "bytes")
        super().end_headers()

    def _json(self, code, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0 or length > MAX_BODY:
            return None
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def do_GET(self):
        if self.path.split("?")[0] == "/api/comments":
            with _lock:
                return self._json(200, load_comments())
        if self.headers.get("Range"):
            return self._send_range()
        return super().do_GET()

    def _send_range(self):
        """支持 HTTP Range（206），视频才能拖动进度条。只处理单个区间。"""
        path = self.translate_path(self.path)
        if not os.path.isfile(path):
            return super().do_GET()
        size = os.path.getsize(path)
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers["Range"].strip())
        if not m or (not m[1] and not m[2]):
            return super().do_GET()
        if m[1]:
            start = int(m[1])
            end = min(int(m[2]), size - 1) if m[2] else size - 1
        else:  # bytes=-N：最后 N 个字节
            start, end = max(0, size - int(m[2])), size - 1
        if start >= size or start > end:
            self.send_response(416)
            self.send_header("Content-Range", f"bytes */{size}")
            self.end_headers()
            return
        length = end - start + 1
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(length))
        self.end_headers()
        try:
            with open(path, "rb") as f:
                f.seek(start)
                remaining = length
                while remaining > 0:
                    chunk = f.read(min(256 * 1024, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # 浏览器拖动时会主动断开旧请求，属正常情况

    def do_POST(self):
        if self.path != "/api/comments":
            return self._json(404, {"error": "not found"})
        data = self._read_json()
        if data is None:
            return self._json(400, {"error": "invalid json"})
        image = data.pop("image", None)
        item = {k: v for k, v in data.items() if k in ALLOWED_KEYS}
        if item.get("kind") not in KINDS:
            return self._json(400, {"error": "bad kind"})
        if not isinstance(item.get("comment"), str) or not item["comment"].strip():
            return self._json(400, {"error": "comment is empty"})
        if len(json.dumps(item, ensure_ascii=False)) > MAX_META:
            return self._json(400, {"error": "payload too large"})

        cid = uuid.uuid4().hex[:8]
        item = {"id": cid, "status": "open",
                "created": datetime.now().isoformat(timespec="seconds"), **item}
        path = save_image(cid, image) if image else None
        if path:
            item["image"] = path
        with _lock:
            items = load_comments()
            items.append(item)
            save_comments(items)
        return self._json(201, item)

    def do_DELETE(self):
        prefix = "/api/comments/"
        if not self.path.startswith(prefix):
            return self._json(404, {"error": "not found"})
        cid = self.path[len(prefix):]
        with _lock:
            items = load_comments()
            kept = [c for c in items if c.get("id") != cid]
            if len(kept) == len(items):
                return self._json(404, {"error": "no such comment"})
            save_comments(kept)
        img = IMAGE_DIR / f"{cid}.png"
        if cid.isalnum() and img.exists():
            img.unlink()
        return self._json(200, {"deleted": cid})


def main():
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    handler = partial(Handler, directory=str(ROOT))
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    print(f"预览: http://localhost:{port}/")
    print(f"批注: http://localhost:{port}/?review=1")
    print(f"批注文件: {COMMENTS_FILE}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
