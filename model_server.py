# -*- coding: utf-8 -*-
"""OneRoll Vast.ai Serverless 数字人口型推理后端（RTX 4090 极致省钱+高质量版）。

核心优化：
1. 进程内常驻 WarmLatentSyncRunner：首次请求懒加载 UNet + VAE + Whisper 到 4090 显存（~2.8GB），
   后续请求 0 秒加载直接推理（每条立省 ~18-25 秒计费时长）；
2. DeepCache 自动加速：步数 >= 8 时自动启用 DeepCache（扩散耗时降 ~40%，嘴部画质几乎无损），
   每次推理前重置 restorer.p_bias=None 防止跨片偏置污染；
3. 自动开启 TF32 + cudnn.benchmark + cv2.setNumThreads(1)；
4. 若进程内加载或运行出现任何不兼容，自动无缝回落到 scripts.inference 子进程（带 stdin=DEVNULL 永不卡死）。
"""
from __future__ import annotations

import base64
import inspect
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HOST = os.environ.get("MODEL_SERVER_HOST", "127.0.0.1")
PORT = int(os.environ.get("MODEL_SERVER_PORT", os.environ.get("PORT", "8000")))

LATENTSYNC_DIR = Path(os.environ.get("LATENTSYNC_DIR", "/opt/LatentSync"))
LATENTSYNC_PYTHON = os.environ.get("LATENTSYNC_PYTHON", "python3")
UNET_CONFIG_REL = os.environ.get("LATENTSYNC_UNET_CONFIG", "configs/unet/stage2.yaml")
CKPT_REL = os.environ.get("LATENTSYNC_CKPT", "checkpoints/latentsync_unet.pt")
VAE_MODEL_ID = os.environ.get("LATENTSYNC_VAE_PATH", "stabilityai/sd-vae-ft-mse")

DEFAULT_CMD_TEMPLATE = (
    "{python} -m scripts.inference "
    "--unet_config_path " + UNET_CONFIG_REL + " "
    "--inference_ckpt_path " + CKPT_REL + " "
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
USE_WARM_RUNNER = os.environ.get("ONEROLL_WARM_RUNNER", "1").strip() in ("1", "true", "yes")
DEEPCACHE_MIN_STEPS = int(os.environ.get("ONEROLL_DEEPCACHE_MIN_STEPS", "8"))

_GPU_LOCK = threading.Lock()
_STATS = {
    "started_at": time.time(),
    "jobs_total": 0,
    "jobs_ok": 0,
    "jobs_failed": 0,
    "last_job_sec": 0.0,
    "warm_loaded": False,
    "busy": False,
}
_STATS_LOCK = threading.Lock()


class WarmLatentSyncRunner:
    """进程内显存常驻 LatentSync 1.5 推理器（带 DeepCache 与跨片 p_bias 重置）。"""

    def __init__(self) -> None:
        self._pipeline = None
        self._config = None
        self._dtype = None
        self._dc_helper = None
        self._dc_enabled = False
        self._init_error: str | None = None

    def _ensure_loaded(self) -> None:
        if self._pipeline is not None:
            return
        if self._init_error is not None:
            raise RuntimeError(self._init_error)

        t0 = time.time()
        try:
            os.environ.setdefault("OMP_NUM_THREADS", "4")
            os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
            os.environ.setdefault("MKL_NUM_THREADS", "4")
            try:
                import cv2  # type: ignore[import-not-found]
                cv2.setNumThreads(1)
            except Exception:
                pass

            import torch  # type: ignore[import-not-found]
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.backends.cudnn.benchmark = True

            if str(LATENTSYNC_DIR) not in sys.path:
                sys.path.insert(0, str(LATENTSYNC_DIR))

            from omegaconf import OmegaConf  # type: ignore[import-not-found]
            from diffusers import AutoencoderKL, DDIMScheduler  # type: ignore[import-not-found]
            from latentsync.models.unet import UNet3DConditionModel  # type: ignore[import-not-found]
            from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline  # type: ignore[import-not-found]
            from latentsync.whisper.audio2feature import Audio2Feature  # type: ignore[import-not-found]

            prev_cwd = os.getcwd()
            os.chdir(str(LATENTSYNC_DIR))
            try:
                config = OmegaConf.load(str(LATENTSYNC_DIR / UNET_CONFIG_REL))
                is_fp16 = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] > 7
                dtype = torch.float16 if is_fp16 else torch.float32

                scheduler = DDIMScheduler.from_pretrained("configs")
                whisper_path = (
                    "checkpoints/whisper/small.pt"
                    if int(config.model.cross_attention_dim) == 768
                    else "checkpoints/whisper/tiny.pt"
                )
                audio_encoder = Audio2Feature(
                    model_path=whisper_path,
                    device="cuda",
                    num_frames=config.data.num_frames,
                    audio_feat_length=config.data.audio_feat_length,
                )

                local_vae = LATENTSYNC_DIR / "checkpoints" / "sd-vae-ft-mse"
                vae_src = str(local_vae) if (local_vae / "config.json").is_file() else VAE_MODEL_ID
                vae = AutoencoderKL.from_pretrained(vae_src, torch_dtype=dtype)
                vae.config.scaling_factor = 0.18215
                vae.config.shift_factor = 0

                denoising_unet, _ = UNet3DConditionModel.from_pretrained(
                    OmegaConf.to_container(config.model),
                    str(LATENTSYNC_DIR / CKPT_REL),
                    device="cpu",
                )
                denoising_unet = denoising_unet.to(dtype=dtype)

                init_params = set(inspect.signature(LipsyncPipeline.__init__).parameters.keys())
                unet_kwarg = "unet" if "unet" in init_params else "denoising_unet"
                pipeline_kwargs = {
                    "vae": vae,
                    "audio_encoder": audio_encoder,
                    unet_kwarg: denoising_unet,
                    "scheduler": scheduler,
                }
                pipeline = LipsyncPipeline(**pipeline_kwargs).to("cuda")
                print(f"[warm_runner] initialized LipsyncPipeline using {unet_kwarg}=", flush=True)

                try:
                    from DeepCache import DeepCacheSDHelper  # type: ignore[import-not-found]
                    helper = DeepCacheSDHelper(pipe=pipeline)
                    helper.set_params(cache_interval=3, cache_branch_id=0)
                    self._dc_helper = helper
                    self._dc_enabled = False
                except Exception as dc_exc:
                    print(f"[warm_runner] DeepCache unavailable, continuing without it: {dc_exc}", flush=True)
                    self._dc_helper = None

                self._pipeline = pipeline
                self._config = config
                self._dtype = dtype
                with _STATS_LOCK:
                    _STATS["warm_loaded"] = True
                print(f"[warm_runner] loaded LatentSync 1.5 into VRAM in {time.time() - t0:.2f}s (vae={vae_src})", flush=True)
            finally:
                os.chdir(prev_cwd)
        except Exception as exc:
            self._init_error = f"WarmLatentSyncRunner init failed: {exc}"
            print(f"[warm_runner] {self._init_error}", flush=True)
            raise

    def preload(self) -> dict:
        """预热加载 UNet/VAE/Whisper 以及 ImageProcessor（InsightFace buffalo_l），让首单 0 加载等待。"""
        t0 = time.time()
        self._ensure_loaded()
        ip_loaded = False
        prev_cwd = os.getcwd()
        os.chdir(str(LATENTSYNC_DIR))
        try:
            cfg = self._config
            res = int(cfg.data.resolution)
            mask_path = str(getattr(cfg.data, "mask_image_path", None) or "latentsync/utils/mask.png")
            key = (res, mask_path)
            cache = getattr(self._pipeline, "_ip_cache", None)
            if cache is None:
                cache = {}
                self._pipeline._ip_cache = cache
            if key not in cache:
                from latentsync.utils.image_processor import ImageProcessor, load_fixed_mask  # type: ignore[import-not-found]
                mask_img = load_fixed_mask(res, mask_path)
                cache[key] = ImageProcessor(res, device="cuda", mask_image=mask_img)
                ip_loaded = True
            self._pipeline.image_processor = cache[key]
        except Exception as exc:
            print(f"[warm_runner] preload ImageProcessor warning: {exc}", flush=True)
        finally:
            os.chdir(prev_cwd)
        return {"preloaded": True, "ip_loaded_now": ip_loaded, "preload_sec": round(time.time() - t0, 3)}

    def run(
        self,
        video_in: Path,
        audio_in: Path,
        video_out: Path,
        *,
        steps: int,
        guidance: float,
        seed: int,
    ) -> dict:
        t_load = time.time()
        was_loaded = self._pipeline is not None
        self._ensure_loaded()
        load_sec = 0.0 if was_loaded else round(time.time() - t_load, 3)
        import torch  # type: ignore[import-not-found]
        from accelerate.utils import set_seed  # type: ignore[import-not-found]

        if seed != -1:
            set_seed(seed)
        else:
            torch.seed()

        # 动态切换 DeepCache（步数 >= 8 开启，避免多次 enable 叠加）
        want_dc = self._dc_helper is not None and steps >= DEEPCACHE_MIN_STEPS
        if self._dc_helper is not None and want_dc != self._dc_enabled:
            if want_dc:
                self._dc_helper.enable()
            else:
                self._dc_helper.disable()
            self._dc_enabled = want_dc

        # 关键防污染：每次推理前重置 restorer.p_bias，防止上一段人脸偏置污染下一段第 0 帧
        ip = getattr(self._pipeline, "image_processor", None)
        restorer = getattr(ip, "restorer", None) if ip is not None else None
        if restorer is not None and hasattr(restorer, "p_bias"):
            restorer.p_bias = None

        cfg = self._config
        all_kwargs = {
            "video_path": str(video_in),
            "audio_path": str(audio_in),
            "video_out_path": str(video_out),
            "video_mask_path": str(video_out).replace(".mp4", "_mask.mp4"),
            "num_frames": cfg.data.num_frames,
            "num_inference_steps": steps,
            "guidance_scale": guidance,
            "weight_dtype": self._dtype,
            "width": cfg.data.resolution,
            "height": cfg.data.resolution,
            "mask_image_path": getattr(cfg.data, "mask_image_path", None),
            "temp_dir": str(video_out.parent / "ls_temp"),
        }
        sig = inspect.signature(self._pipeline.__call__)
        accepted = set(sig.parameters.keys())
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        call_kwargs = (
            {k: v for k, v in all_kwargs.items() if v is not None}
            if has_var_kw
            else {k: v for k, v in all_kwargs.items() if k in accepted and v is not None}
        )

        prev_cwd = os.getcwd()
        os.chdir(str(LATENTSYNC_DIR))
        t_infer = time.time()
        try:
            self._pipeline(**call_kwargs)
        finally:
            os.chdir(prev_cwd)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        infer_sec = round(time.time() - t_infer, 3)

        ort_providers: list[str] = []
        try:
            import onnxruntime  # type: ignore[import-not-found]
            ort_providers = list(onnxruntime.get_available_providers())
        except Exception:
            pass

        return {
            "warm": True,
            "deepcache": self._dc_enabled,
            "load_sec": load_sec,
            "infer_sec": infer_sec,
            "encoder_used": str(getattr(self._pipeline, "_last_encoder_used", "unknown")),
            "ort_providers": ort_providers,
        }


_WARM_RUNNER = WarmLatentSyncRunner()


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
            stdin=subprocess.DEVNULL,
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
    ckpt = LATENTSYNC_DIR / CKPT_REL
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


def _run_subprocess_inference(
    video_in: Path,
    audio_in: Path,
    video_out: Path,
    *,
    steps: int,
    guidance: float,
    seed: int,
) -> dict:
    cmd_str = LATENTSYNC_CMD_TEMPLATE.format(
        python=shlex.quote(LATENTSYNC_PYTHON),
        video=shlex.quote(str(video_in)),
        audio=shlex.quote(str(audio_in)),
        output=shlex.quote(str(video_out)),
        steps=steps,
        guidance=guidance,
        seed=seed,
    )
    use_dc = steps >= DEEPCACHE_MIN_STEPS
    if use_dc:
        cmd_str += " --enable_deepcache"
    cmd = shlex.split(cmd_str)
    proc = subprocess.run(
        cmd,
        cwd=str(LATENTSYNC_DIR),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=INFERENCE_TIMEOUT_SEC,
        check=False,
    )
    if proc.returncode != 0 or not video_out.is_file():
        tail = ((proc.stderr or "") + "\n" + (proc.stdout or ""))[-1200:].strip()
        raise RuntimeError(f"LatentSync failed (code={proc.returncode}): {tail}")
    return {"warm": False, "deepcache": use_dc}


def _run_lipsync(payload: dict) -> dict:
    steps = max(4, min(60, int(payload.get("inference_steps", 10))))
    guidance = max(1.0, min(5.0, float(payload.get("guidance_scale", 1.5))))
    seed = int(payload.get("seed", 1247))
    output_upload_url = str(payload.get("output_upload_url") or "").strip()
    return_b64 = bool(payload.get("return_base64", not output_upload_url))

    workdir = Path(tempfile.mkdtemp(prefix="oneroll_ls_"))
    t0 = time.time()
    run_meta: dict = {"warm": False, "deepcache": False}
    try:
        video_in = workdir / "input.mp4"
        audio_in = workdir / "input.wav"
        video_out = workdir / "output.mp4"

        _write_input(payload, "video_url", "video_b64", video_in, "video")
        _write_input(payload, "audio_url", "audio_b64", audio_in, "audio")

        if MOCK_MODE:
            shutil.copyfile(video_in, video_out)
        elif USE_WARM_RUNNER:
            try:
                run_meta = _WARM_RUNNER.run(
                    video_in,
                    audio_in,
                    video_out,
                    steps=steps,
                    guidance=guidance,
                    seed=seed,
                )
            except Exception as warm_exc:
                reason = str(warm_exc)[:240]
                print(f"[model_server] warm runner fallback to subprocess: {reason}", flush=True)
                run_meta = _run_subprocess_inference(
                    video_in,
                    audio_in,
                    video_out,
                    steps=steps,
                    guidance=guidance,
                    seed=seed,
                )
                run_meta["warm_fallback_reason"] = reason
        else:
            run_meta = _run_subprocess_inference(
                video_in,
                audio_in,
                video_out,
                steps=steps,
                guidance=guidance,
                seed=seed,
            )

        if not video_out.is_file():
            raise RuntimeError("LatentSync completed without writing output.mp4")

        size_bytes = video_out.stat().st_size
        elapsed = round(time.time() - t0, 3)
        result: dict = {
            "ok": True,
            "mock": MOCK_MODE,
            "warm": bool(run_meta.get("warm")),
            "deepcache": bool(run_meta.get("deepcache")),
            "elapsed_sec": elapsed,
            "size_bytes": size_bytes,
            "inference_steps": steps,
            "guidance_scale": guidance,
            "seed": seed,
        }
        for k in ("load_sec", "infer_sec", "encoder_used", "ort_providers", "warm_fallback_reason"):
            if k in run_meta and run_meta[k] is not None:
                result[k] = run_meta[k]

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
    server_version = "OneRollVastModelServer/2.0"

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
                stats["warm_error"] = _WARM_RUNNER._init_error
            code = 200 if ready else 503
            self._send_json(
                code,
                {
                    "ok": ready,
                    "status": "healthy" if ready else "loading",
                    "reason": reason,
                    "mock": MOCK_MODE,
                    "warm_runner": USE_WARM_RUNNER,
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
            resp_obj: dict = {"ok": ready, "status": "healthy" if ready else "loading", "reason": reason}
            if ready and not MOCK_MODE and USE_WARM_RUNNER:
                try:
                    with _GPU_LOCK:
                        resp_obj.update(_WARM_RUNNER.preload())
                except Exception as exc:
                    resp_obj["preload_warning"] = str(exc)[:240]
                    print(f"[model_server] warmup preload warning: {resp_obj['preload_warning']}", flush=True)
            self._send_json(200 if ready else 503, resp_obj)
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
    print(f"[model_server] listening on http://{HOST}:{PORT} (mock={MOCK_MODE}, warm={USE_WARM_RUNNER})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
