"""A local server that plays fal, for the real tools and the real ``requests`` stack."""

from __future__ import annotations

import http.server
import json
import threading
import time

import pytest
import requests

from tools.video.gemini_omni_fal import GeminiOmniFalVideo
from tools.video.kling_video import KlingVideo
from tools.video.minimax_fal_video import MiniMaxFalVideo
from tools.video.seedance_video import SeedanceVideo
from tools.video.veo_video import VeoVideo

TOOLS = [SeedanceVideo, KlingVideo, VeoVideo, MiniMaxFalVideo, GeminiOmniFalVideo]
MEDIA_URL = "https://media.test/out.mp4?signature=secret-signature"
VIDEO = b"video-bytes" * 100
KEY = "secret-key"


class FakeFal:
    """Scripted answers per kind of request; when a script runs out, the request succeeds."""

    def __init__(self):
        self.requests: list[tuple[str, str]] = []
        self.payloads: list[dict] = []
        self.script: dict[str, list] = {"submit": [], "status": [], "result": [], "download": []}

    def count(self, kind):
        return sum(1 for seen, _ in self.requests if seen == kind)

    def answer(self, kind, job):
        base = f"https://queue.fal.run/owner/app/requests/{job}"
        if self.script[kind]:
            return self.script[kind].pop(0)
        return {
            "submit": (200, {"request_id": job, "status_url": f"{base}/status", "response_url": base}),
            "status": (200, {"status": "COMPLETED"}),
            "result": (200, {"video": {"url": MEDIA_URL}, "seed": 7}),
            "download": (200, VIDEO),
        }[kind]


@pytest.fixture
def fal(monkeypatch, tmp_path):
    fake = FakeFal()

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def handle_kind(self, kind, job):
            fake.requests.append((kind, self.path))
            answer = fake.answer(kind, job)
            if answer == "drop":
                self.close_connection = True
                return
            status, body, *headers = answer
            raw = body if isinstance(body, bytes) else json.dumps(body).encode()
            headers = headers[0] if headers else {}
            self.send_response(status)
            for name, value in {"Content-Length": str(len(raw)), **headers}.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(raw)
            self.close_connection = True

        def do_POST(self):
            fake.payloads.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            self.handle_kind("submit", f"job-{len(fake.payloads)}")

        def do_GET(self):
            if self.headers["X-Host"] == "media.test":
                assert "Authorization" not in self.headers
                self.handle_kind("download", "")
            elif self.path.endswith("/status"):
                self.handle_kind("status", self.path.split("/")[-2])
            else:
                self.handle_kind("result", self.path.split("/")[-1])

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    real_send = requests.Session.send

    def local_send(self, request, **kwargs):
        host, _, path = request.url.removeprefix("https://").partition("/")
        request.headers["X-Host"] = host
        request.url = f"http://127.0.0.1:{server.server_port}/{path}"
        return real_send(self, request, **{**kwargs, "proxies": {}})

    real_sleep = time.sleep
    clock = {"now": 1000.0}
    fake.sleeps = []

    def sleep(seconds):
        if seconds < 1:  # subprocess and threading
            return real_sleep(seconds)
        fake.sleeps.append(seconds)
        clock["now"] += seconds

    monkeypatch.setattr(requests.Session, "send", local_send)
    monkeypatch.setattr(time, "sleep", sleep)
    monkeypatch.setattr(time, "monotonic", lambda: clock["now"])
    monkeypatch.setenv("FAL_KEY", KEY)
    for name in ("GOOGLE_APPLICATION_CREDENTIALS", "GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.chdir(tmp_path)
    yield fake
    server.shutdown()
    server.server_close()


def run(tool, tmp_path, **extra):
    return tool().execute({"prompt": "a cat", "output_path": str(tmp_path / "clip.mp4"), **extra})


def assert_recoverable(result, tool):
    assert not result.success
    assert result.data["resume_job"]["request_id"] == "job-1"
    assert "job-1" in result.error and "resume_job" in result.error and tool.name in result.error
    for secret in (KEY, "secret-signature", "media.test"):
        assert secret not in result.error
        assert secret not in json.dumps(result.data)
