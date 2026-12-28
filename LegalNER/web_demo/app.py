"""Máy chủ web demo LegalNER-Zero. Chạy: python app.py"""
import argparse
import json
import os
import threading
import traceback
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

HERE = Path(__file__).resolve().parent
CACHE = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"
NEEDED = ("models--tencent--Hy-MT2-1.8B/snapshots/*/model.safetensors", "models--microsoft--mdeberta-v3-base/snapshots/*/spm.model")
if all(any(CACHE.glob(p)) for p in NEEDED) and any(
    [(HERE / "models/legalgliner/gliner_config.json").exists(), *CACHE.glob("models--urchade--gliner_multi-v2.1/snapshots/*/model.safetensors")]
):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # đã tải đủ: chạy không cần mạng
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import documents  # noqa: E402
from engine import Engine  # noqa: E402

MAX_FILE, MAX_TEXT = 20_000_000, 60_000
TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css", ".js": "text/javascript", ".woff2": "font/woff2"}
state = {"ready": False, "error": None, "engine": None}
busy = threading.Lock()


def load():
    try:
        state["engine"] = Engine()
        state["ready"] = True
        print("Đã sẵn sàng.")
    except Exception as e:
        traceback.print_exc()
        state["error"] = f"{type(e).__name__}: {e}"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def allowed(self):
        # Chỉ nhận yêu cầu từ chính máy này.
        host = self.headers.get("Host", "").rsplit(":", 1)[0]
        if host in ("127.0.0.1", "localhost"):
            return True
        self.reply({"error": "Không được phép."}, 403)
        return False

    def reply(self, obj, status=200):
        self.send(json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8", status)

    def send(self, body, kind, status=200):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def body(self, kind, limit):
        size = int(self.headers.get("Content-Length") or 0)
        if self.headers.get("Content-Type", "").split(";")[0] != kind:
            self.reply({"error": "Yêu cầu không hợp lệ."}, 415)
        elif size > limit:
            self.reply({"error": "Tệp quá lớn, tối đa 20 MB."}, 413)
        else:
            return self.rfile.read(size)

    def do_GET(self):
        if not self.allowed():
            return
        path = unquote(self.path.split("?")[0])
        if path == "/api/status":
            info = state["engine"].info() if state["ready"] else None
            return self.reply({"ready": state["ready"], "error": state["error"], "info": info})
        if path == "/api/examples":
            files = sorted((HERE / "examples").glob("*.txt"))
            return self.reply([{"name": f.stem.split("_", 1)[-1], "text": f.read_text(encoding="utf-8")} for f in files])
        file = (HERE / "static" / ("index.html" if path == "/" else path.lstrip("/"))).resolve()
        if file.is_file() and (HERE / "static").resolve() in file.parents and file.suffix in TYPES:
            return self.send(file.read_bytes(), TYPES[file.suffix])
        self.reply({"error": "Không có trang này."}, 404)

    def do_POST(self):
        if not self.allowed():
            return
        if self.path == "/api/open":
            data = self.body("application/octet-stream", MAX_FILE)
            if data is None:
                return
            try:
                return self.reply({"text": documents.read(unquote(self.headers.get("X-File-Name", "")), data)})
            except documents.CannotRead as e:
                return self.reply({"error": str(e)}, 422)
        if self.path == "/api/translate":
            return self.translate()
        self.reply({"error": "Không có trang này."}, 404)

    def translate(self):
        raw = self.body("application/json", 1_000_000)
        if raw is None:
            return
        try:
            req = json.loads(raw)
            text, source = str(req["text"]), req["source"]
            assert source in ("vi", "en")
        except (ValueError, KeyError, TypeError, AssertionError):
            return self.reply({"error": "Yêu cầu không hợp lệ."}, 400)
        if not state["ready"]:
            return self.reply({"error": "Mô hình chưa tải xong."}, 503)
        if not text.strip():
            return self.reply({"error": "Chưa có văn bản để dịch."}, 400)
        if len(text) > MAX_TEXT:
            return self.reply({"error": f"Văn bản dài {len(text):,} ký tự, tối đa {MAX_TEXT:,}. Hãy dịch từng phần.".replace(",", ".")}, 413)
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        def emit(event):  # trình duyệt đóng kết nối thì lệnh ghi báo lỗi và việc dịch dừng lại
            self.wfile.write(json.dumps(event, ensure_ascii=False).encode() + b"\n")
            self.wfile.flush()

        with busy:
            try:
                state["engine"].translate(text, source, emit)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            except Exception:
                traceback.print_exc()
                emit({"type": "error", "message": "Dịch bị lỗi giữa chừng. Xem chi tiết ở cửa sổ dòng lệnh."})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")
    a = p.parse_args()
    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    url = f"http://127.0.0.1:{a.port}"
    print(f"Mở {url} trong trình duyệt. Nhấn Ctrl+C để dừng.\nĐang tải mô hình, lần đầu cần tải khoảng 5,3 GB.")
    threading.Thread(target=load, daemon=True).start()
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nĐã dừng.")


if __name__ == "__main__":
    main()
