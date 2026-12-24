# -*- coding: utf-8 -*-
"""OneRoll Vast.ai Serverless 数字人口型推理后端（纯标准库，无额外 Web 框架依赖）。

在 Vast.ai GPU Worker 容器内部监听 127.0.0.1:8000（可由 PORT 覆盖），供 pyworker.py 代理转发：
- GET  /health       : 健康检查（返回模型/GPU/队列就绪状态）
- POST /api/lipsync  : 接收音视频 URL 或 Base64，调用 LatentSync 推理并上传/返回结果
"""
from __future__ import annotations

import base64
import json
import os
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOST = os.environ.get("MODEL_SERVER_HOST", "127.0.0.1")
PORT = int(os.environ.get("MODEL_SERVER_PORT", os.environ.get("PORT", "8000")))

# LatentSync 部署根目录（容器内默认 /opt/LatentSync，可在环境变量覆盖）
LATENTSYNC_DIR = Path(os.environ.get("LATENTSYNC_DIR", "/opt/LatentSync"))
LATENTSYNC_PYTHON = os.environ.get("LATENTSYNC_PYTHON", "python3")
# 默认推理命令模板（占位符：{video} {audio} {output} {steps} {guidance} {seed}）
DEFAULT_CMD_TEMPLATE = (
    "{python} -m scripts.inference "
    "--unet_config_path configs/unet/stage2.yaml "
    "--inference_ckpt_path checkpoints/latentsync_unet.pt "
    "--inference_steps {steps} "
    "--guidance_scale {guidance} "
    "--seed {seed} "
    "--video_path {video} "
    "--audio_path {audio} "
    "--video_out_path {output}"
)
LATENTSYNC_CMD_TEMPLATE = os.environ.get("LATENTSYNC_CMD_TEMPLATE", DEFAULT_CMD_TEMPLATE)
INFERENCE_TIMEOUT_SEC = int(os.environ.get("INFERENCE_TIMEOUT_SEC", "900"))
MAX_DOWNLOAD_MB = int(os.environ.get("MAX_DOWNLOAD_MB", "512"))
MAX_RETURN_B64_MB = int(os.environ.get("MAX_RETURN_B64_MB", "64"))
MOCK_MODE = os.environ.get("ONEROLL_VAST_MOCK", "0").strip() in ("1", "true", "yes")

_GPU_LOCK = threading.Lock()
_STATS = {
    "started_at": time.time(),
    "jobs_total": 0,
    "jobs_ok": 0,
    "jobs_failed": 0,
    "last_job_sec": 0.0,
    "busy": False,
}
_STATS_LOCK = threading.Lock()


def _check_gpu() -> dict:
    if MOCK_MODE:
        return {"available": True, "name": "mock-gpu", "memory_total_mb": 24576}
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.free",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            line = proc.stdout.strip().splitlines()[0]
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                return {
                    "available": True,
                    "name": parts[0],
                    "memory_total_mb": int(float(parts[1])),
                    "memory_free_mb": int(float(parts[2])),
                }
    except Exception:
        pass
    return {"available": False, "name": "", "memory_total_mb": 0}


def _check_ready() -> tuple[bool, str]:
    if MOCK_MODE:
        return True, "mock_ready"
    ckpt = LATENTSYNC_DIR / "checkpoints" / "latentsync_unet.pt"
    if not LATENTSYNC_DIR.is_dir():
        return False, f"LATENTSYNC_DIR not found: {LATENTSYNC_DIR}"
    if not ckpt.is_file():
        return False, f"checkpoint not found: {ckpt}"
    return True, "ready"


def _download_to(url: str, dest: Path, max_mb: int = MAX_DOWNLOAD_MB) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "OneRoll-Vast-Worker/1.0"})
    max_bytes = max_mb * 1024 * 1024
    written = 0
    with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as fp:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                raise ValueError(f"download exceeds {max_mb} MB limit")
            fp.write(chunk)


def _upload_put(url: str, src: Path, content_type: str = "video/mp4") -> None:
    data = src.read_bytes()
    req = urllib.request.Request(
        url,
        data=data,
        method="PUT",
        headers={"Content-Type": content_type, "Content-Length": str(len(data))},
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        if resp.status >= 400:
            raise RuntimeError(f"upload failed with HTTP {resp.status}")


def _write_input(
    payload: dict,
    url_key: str,
    b64_key: str,
    dest: Path,
    label: str,
) -> None:
    url = str(payload.get(url_key) or "").strip()
    b64 = str(payload.get(b64_key) or "").strip()
    if url:
        _download_to(url, dest)
        return
    if b64:
        if "," in b64 and b64.startswith("data:"):
            b64 = b64.split(",", 1)[1]
        dest.write_bytes(base64.b64decode(b64))
        return
    raise ValueError(f"missing {label}: provide '{url_key}' or '{b64_key}'")


def _run_lipsync(payload: dict) -> dict:
    steps = max(4, min(60, int(payload.get("inference_steps", 20))))
    guidance = max(1.0, min(5.0, float(payload.get("guidance_scale", 1.5))))
    seed = int(payload.get("seed", 1247))
    output_upload_url = str(payload.get("output_upload_url") or "").strip()
    return_b64 = bool(payload.get("return_base64", not output_upload_url))

    workdir = Path(tempfile.mkdtemp(prefix="oneroll_ls_"))
    t0 = time.time()
    try:
        video_in = workdir / "input.mp4"
        audio_in = workdir / "input.wav"
        video_out = workdir / "output.mp4"

        _write_input(payload, "video_url", "video_b64", video_in, "video")
        _write_input(payload, "audio_url", "audio_b64", audio_in, "audio")

        if MOCK_MODE:
            shutil.copyfile(video_in, video_out)
        else:
            cmd_str = LATENTSYNC_CMD_TEMPLATE.format(
                python=shlex.quote(LATENTSYNC_PYTHON),
                video=shlex.quote(str(video_in)),
                audio=shlex.quote(str(audio_in)),
                output=shlex.quote(str(video_out)),
                steps=steps,
                guidance=guidance,
                seed=seed,
            )
            cmd = shlex.split(cmd_str)
            proc = subprocess.run(
                cmd,
                cwd=str(LATENTSYNC_DIR),
                capture_output=True,
                text=True,
                timeout=INFERENCE_TIMEOUT_SEC,
                check=False,
            )
            if proc.returncode != 0 or not video_out.is_file():
                tail = ((proc.stderr or "") + "\n" + (proc.stdout or ""))[-1200:].strip()
                raise RuntimeError(f"LatentSync failed (code={proc.returncode}): {tail}")

        size_bytes = video_out.stat().st_size
        elapsed = round(time.time() - t0, 3)
        result: dict = {
            "ok": True,
            "mock": MOCK_MODE,
            "elapsed_sec": elapsed,
            "size_bytes": size_bytes,
            "inference_steps": steps,
            "guidance_scale": guidance,
            "seed": seed,
        }

        if output_upload_url:
            _upload_put(output_upload_url, video_out, "video/mp4")
            result["uploaded"] = True

        if return_b64:
            if size_bytes > MAX_RETURN_B64_MB * 1024 * 1024:
                raise ValueError(
                    f"output ({size_bytes} bytes) exceeds MAX_RETURN_B64_MB={MAX_RETURN_B64_MB}; "
                    "pass 'output_upload_url' instead"
                )
            result["output_b64"] = base64.b64encode(video_out.read_bytes()).decode("ascii")
            result["mime_type"] = "video/mp4"

        return result
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


class Handler(BaseHTTPRequestHandler):
    server_version = "OneRollVastModelServer/1.0"

    def log_message(self, fmt: str, *args) -> None:  # noqa: A002
        msg = fmt % args
        print(f"[model_server] {self.address_string()} - {msg}", flush=True)

    def _send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/health", "/healthcheck", "/"):
            ready, reason = _check_ready()
            gpu = _check_gpu()
            with _STATS_LOCK:
                stats = dict(_STATS)
            code = 200 if ready else 503
            self._send_json(
                code,
                {
                    "ok": ready,
                    "status": "healthy" if ready else "loading",
                    "reason": reason,
                    "mock": MOCK_MODE,
                    "gpu": gpu,
                    "stats": stats,
                },
            )
            return
        self._send_json(404, {"ok": False, "error": f"not found: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path == "/api/warmup":
            ready, reason = _check_ready()
            self._send_json(200 if ready else 503, {"ok": ready, "status": "healthy" if ready else "loading", "reason": reason})
            return
        if path != "/api/lipsync":
            self._send_json(404, {"ok": False, "error": f"not found: {path}"})
            return

        length = int(self.headers.get("Content-Length") or "0")
        body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            payload = json.loads(body.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("JSON body must be an object")
        except Exception as exc:
            self._send_json(400, {"ok": False, "error": f"invalid JSON: {exc}"})
            return

        t_wait = time.time()
        with _GPU_LOCK:
            queue_waited = round(time.time() - t_wait, 3)
            with _STATS_LOCK:
                _STATS["busy"] = True
                _STATS["jobs_total"] += 1
            try:
                res = _run_lipsync(payload)
                res["queue_waited_sec"] = queue_waited
                with _STATS_LOCK:
                    _STATS["jobs_ok"] += 1
                    _STATS["last_job_sec"] = res["elapsed_sec"]
                self._send_json(200, res)
            except ValueError as exc:
                with _STATS_LOCK:
                    _STATS["jobs_failed"] += 1
                self._send_json(400, {"ok": False, "error": str(exc)})
            except subprocess.TimeoutExpired:
                with _STATS_LOCK:
                    _STATS["jobs_failed"] += 1
                self._send_json(504, {"ok": False, "error": f"inference timeout after {INFERENCE_TIMEOUT_SEC}s"})
            except Exception as exc:
                with _STATS_LOCK:
                    _STATS["jobs_failed"] += 1
                self._send_json(500, {"ok": False, "error": str(exc)})
            finally:
                with _STATS_LOCK:
                    _STATS["busy"] = False


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[model_server] listening on http://{HOST}:{PORT} (mock={MOCK_MODE})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
