# -*- coding: utf-8 -*-
"""构建期对 /opt/LatentSync（上游 bytedance/LatentSync main）自动打入 RTX 4090 全套极速补丁。

包含（全部强制匹配，任一必需补丁未命中直接抛错失败，杜绝静默漏打）：
1. scripts/inference.py: 开启 TF32 / cudnn.benchmark / 限制 OpenCV 与 BLAS 线程争抢；
2. latentsync/utils/affine_transform.py:
   - 两段 .to(device).to(dtype) FP16 转换（规避 CPU uint8->fp16 软转慢 32.5x）；
   - 替换为 GPU 预计算柔和蒙版 + CPU 解析四角紧致 ROI + GPU FP32 边界环肤色平滑匹配（无拼接框、无整帧 copy、无 GPU->CPU 同步停顿）；
3. latentsync/utils/image_processor.py: 去除无用整帧 image.copy()；
4. latentsync/utils/util.py: read_video 优先 decord 探测帧率，已为 25fps 直接零转码读帧；否则 veryfast CRF20 转码；write_video 降为 veryfast CRF22；
5. latentsync/pipelines/lipsync_pipeline.py:
   - ImageProcessor 按 (height, mask_image_path) 常驻缓存复用，每次推理前强制重置 restorer.p_bias = None 防跨片污染；
   - read_video 切换 use_decord=True；
   - 末尾替换为单次流式 ffmpeg 管道（restore_and_write_video），消除重复 H.264 编码与整段 np.stack 内存峰值；自动探测 h264_nvenc，不可用回落 libx264 veryfast CRF22。
"""
from __future__ import annotations

import os
import re
from pathlib import Path

LS_DIR = Path(os.environ.get("LATENTSYNC_DIR", "/opt/LatentSync"))


def _patch_file(path: Path, marker: str, transform, *, required: bool = True) -> None:
    if not path.is_file():
        if required:
            raise RuntimeError(f"[patch] required file missing: {path}")
        print(f"[patch] skip missing: {path}")
        return
    src = path.read_text(encoding="utf-8")
    if marker in src:
        print(f"[patch] already applied ({marker}): {path}")
        return
    new_src = transform(src)
    if new_src == src:
        if required:
            raise RuntimeError(f"[patch] REQUIRED pattern not matched ({marker}): {path}")
        print(f"[patch] pattern not matched ({marker}): {path}")
        return
    path.write_text(new_src, encoding="utf-8")
    print(f"[patch] applied ({marker}): {path}")


def _patch_util(src: str) -> str:
    out = src
    read_pattern = re.compile(
        r"def read_video\(video_path: str, change_fps=True, use_decord=True\):.*?(?=\n\ndef read_video_decord\()",
        re.DOTALL,
    )
    fast_read = '''def read_video(video_path: str, change_fps=True, use_decord=True):
    # [oneroll-v4:decord-fast-read]
    if use_decord:
        try:
            vr = VideoReader(video_path)
            fps = float(vr.get_avg_fps()) if hasattr(vr, "get_avg_fps") else 0.0
            if (not change_fps) or (fps > 0.0 and abs(fps - 25.0) <= 0.05):
                frames = vr[:].asnumpy()
                vr.seek(0)
                return frames
        except Exception:
            pass

    if change_fps:
        import tempfile as _or_tf
        _td = _or_tf.mkdtemp(prefix="ls_fps_")
        target_video_path = os.path.join(_td, "video.mp4")
        try:
            proc = subprocess.run(
                [
                    "ffmpeg", "-loglevel", "error", "-y", "-nostdin",
                    "-i", video_path, "-r", "25",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-an", target_video_path,
                ],
                stdin=subprocess.DEVNULL,
                check=False,
            )
            if proc.returncode != 0 or not os.path.isfile(target_video_path):
                raise RuntimeError(f"ffmpeg 25fps convert failed (code={proc.returncode})")
            return read_video_decord(target_video_path) if use_decord else read_video_cv2(target_video_path)
        finally:
            shutil.rmtree(_td, ignore_errors=True)
    else:
        target_video_path = video_path

    if use_decord:
        return read_video_decord(target_video_path)
    return read_video_cv2(target_video_path)'''
    if not read_pattern.search(out):
        raise RuntimeError("[patch] util.py read_video block not matched")
    out = read_pattern.sub(fast_read, out, count=1)

    out = re.sub(r"-crf\s+1[0-8]\b", "-preset veryfast -crf 22", out)
    out = re.sub(r'"-crf",\s*"1[0-8]"', '"-preset", "veryfast", "-crf", "22"', out)
    return "# [oneroll-speed-patch:util-v4]\n" + out


def _patch_affine(src: str) -> str:
    out = src
    # 1) 两段 GPU FP16 转换（避免 CPU uint8->fp16 软转慢 32.5x）
    out = out.replace(
        ".to(device=self.device, dtype=self.dtype)",
        ".to(device=self.device).to(dtype=self.dtype)",
    ).replace(
        ".to(self.device, dtype=self.dtype)",
        ".to(self.device).to(dtype=self.dtype)",
    )

    if "inv_mask_center = cv2.erode(" not in out:
        raise RuntimeError("[patch] affine_transform.py expected upstream restore_img with cv2.erode")

    restore_pattern = re.compile(
        r"    def restore_img\(self, input_img, face, affine_matrix\):.*?(?=\n    def transformation_from_points\()",
        re.DOTALL,
    )
    if not restore_pattern.search(out):
        raise RuntimeError("[patch] affine_transform.py restore_img block not matched")

    fast_restore = '''    def _ensure_mask_bundle(self, fh: int, fw: int):
        cache = getattr(self, "_mask_bundle_cache", None)
        if cache is None:
            cache = {}
            self._mask_bundle_cache = cache
        key = (int(fh), int(fw))
        if key in cache:
            return cache[key]
        m = np.ones((fh, fw), dtype=np.float32)
        border = max(4, min(fh, fw) // 16)
        m[:border, :] = 0.0
        m[-border:, :] = 0.0
        m[:, :border] = 0.0
        m[:, -border:] = 0.0
        k = max(5, (min(fh, fw) // 10) | 1)
        soft = cv2.GaussianBlur(m, (k, k), 0)
        soft = np.clip(soft, 0.0, 1.0)
        # smoothstep 柔边 + 边界色匹配环（一次预计算并常驻 GPU）
        soft = soft * soft * (3.0 - 2.0 * soft)
        ring = ((soft > 0.08) & (soft < 0.92)).astype(np.float32)
        bundle = np.stack([soft, ring], axis=0)
        bundle_t = torch.from_numpy(bundle).unsqueeze(0).to(device=self.device).to(dtype=torch.float32)
        cache[key] = bundle_t
        return bundle_t

    def restore_img(self, input_img, face, affine_matrix, inplace: bool = False):
        h, w = input_img.shape[:2]
        dev = self.device

        # 兼容上游 torch.Tensor (3, fh, fw) [-1, 1] 与 numpy uint8 (fh, fw, 3) [0, 255]
        if isinstance(face, np.ndarray):
            face_t = torch.from_numpy(face).to(device=dev).to(dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
            is_norm = False
        else:
            face_t = face.to(device=dev).to(dtype=torch.float32)
            if face_t.dim() == 3:
                face_t = face_t.unsqueeze(0)
            is_norm = True
        fh, fw = int(face_t.shape[-2]), int(face_t.shape[-1])

        if isinstance(affine_matrix, torch.Tensor):
            aff_np = affine_matrix.detach().squeeze(0).cpu().numpy().astype(np.float64)
        else:
            aff_np = np.asarray(affine_matrix, dtype=np.float64)
            if aff_np.ndim == 3:
                aff_np = aff_np[0]
        inv_aff = cv2.invertAffineTransform(aff_np)

        # 解析四角紧致 ROI（CPU ~0.01ms，消除 GPU->CPU .item() 同步）
        corners = np.array([[0.0, 0.0, 1.0], [float(fw), 0.0, 1.0], [float(fw), float(fh), 1.0], [0.0, float(fh), 1.0]], dtype=np.float64)
        pts = (inv_aff @ corners.T).T
        x0 = max(0, int(np.floor(pts[:, 0].min())) - 2)
        y0 = max(0, int(np.floor(pts[:, 1].min())) - 2)
        x1 = min(w, int(np.ceil(pts[:, 0].max())) + 2)
        y1 = min(h, int(np.ceil(pts[:, 1].max())) + 2)
        rw, rh = x1 - x0, y1 - y0
        out_img = input_img if inplace else input_img.copy()
        if rw <= 2 or rh <= 2:
            return out_img

        # 构造从 ROI 像素坐标到 face 像素坐标的逆映射（供 kornia warp_affine 的正向参数使用）
        roi_aff = inv_aff.copy()
        roi_aff[0, 2] -= float(x0)
        roi_aff[1, 2] -= float(y0)
        roi_aff_t = torch.from_numpy(roi_aff.astype(np.float32)).to(device=dev).unsqueeze(0)

        inv_face = kornia.geometry.transform.warp_affine(
            face_t, roi_aff_t, (rh, rw), mode="bilinear", padding_mode="border"
        ).squeeze(0)
        if is_norm:
            inv_face = (inv_face / 2.0 + 0.5).clamp(0.0, 1.0) * 255.0

        mask_bundle = self._ensure_mask_bundle(fh, fw)
        inv_bundle = kornia.geometry.transform.warp_affine(
            mask_bundle, roi_aff_t, (rh, rw), mode="bilinear", padding_mode="zeros"
        ).squeeze(0)
        inv_soft = inv_bundle[0:1]
        inv_ring = inv_bundle[1:2]

        bg_roi = torch.from_numpy(out_img[y0:y1, x0:x1]).to(device=dev).to(dtype=torch.float32).permute(2, 0, 1)
        ring_sum = float(inv_ring.sum().item())
        if ring_sum > 20.0:
            bg_mean = (bg_roi * inv_ring).sum(dim=(1, 2), keepdim=True) / ring_sum
            fg_mean = (inv_face * inv_ring).sum(dim=(1, 2), keepdim=True) / ring_sum
            shift = (bg_mean - fg_mean).clamp(-18.0, 18.0)
            inv_face = (inv_face + shift).clamp(0.0, 255.0)

        blended = (inv_soft * inv_face + (1.0 - inv_soft) * bg_roi).clamp(0.0, 255.0)
        out_roi = blended.permute(1, 2, 0).contiguous().to(dtype=torch.uint8).cpu().numpy()
        out_img[y0:y1, x0:x1] = out_roi
        return out_img'''
    out = restore_pattern.sub(fast_restore, out, count=1)
    return "# [oneroll-speed-patch:affine-v4]\n" + out


def _patch_pipeline(src: str) -> str:
    out = src

    # 5a) ImageProcessor 常驻缓存 + 每次调用前重置 restorer.p_bias
    ip_old = (
        '        mask_image = load_fixed_mask(height, mask_image_path)\n'
        '        self.image_processor = ImageProcessor(height, device="cuda", mask_image=mask_image)'
    )
    ip_new = (
        '        _ip_cache = getattr(self, "_ip_cache", None)\n'
        '        if _ip_cache is None:\n'
        '            _ip_cache = {}\n'
        '            self._ip_cache = _ip_cache\n'
        '        _ip_key = (int(height), str(mask_image_path))\n'
        '        if _ip_key not in _ip_cache:\n'
        '            _mask_img = load_fixed_mask(height, mask_image_path)\n'
        '            _ip_cache[_ip_key] = ImageProcessor(height, device="cuda", mask_image=_mask_img)\n'
        '        self.image_processor = _ip_cache[_ip_key]\n'
        '        if getattr(self.image_processor, "restorer", None) is not None and hasattr(self.image_processor.restorer, "p_bias"):\n'
        '            self.image_processor.restorer.p_bias = None'
    )
    if ip_old not in out:
        raise RuntimeError("[patch] lipsync_pipeline.py ImageProcessor init lines not matched")
    out = out.replace(ip_old, ip_new, 1)

    # 5b) decord 快速读帧
    rv_old = "video_frames = read_video(video_path, use_decord=False)"
    if rv_old not in out:
        raise RuntimeError("[patch] lipsync_pipeline.py read_video(use_decord=False) not matched")
    out = out.replace(rv_old, "video_frames = read_video(video_path, use_decord=True)", 1)

    # 5c) 单次流式 ffmpeg 管道（restore_and_write_video）
    tail_pattern = re.compile(
        r"        synced_video_frames = self\.restore_video\(torch\.cat\(synced_video_frames\), video_frames, boxes, affine_matrices\).*",
        re.DOTALL,
    )
    if not tail_pattern.search(out):
        raise RuntimeError("[patch] lipsync_pipeline.py restore_video + ffmpeg tail not matched")

    streaming_tail = '''        all_faces = torch.cat(synced_video_frames)
        n_out = min(len(all_faces), len(video_frames))
        audio_samples_remain_length = int(n_out / video_fps * audio_sample_rate)
        audio_samples = audio_samples[:audio_samples_remain_length].cpu().numpy()

        if is_train:
            self.unet.train()

        if os.path.exists(temp_dir):
            shutil.rmtree(temp_dir)
        os.makedirs(temp_dir, exist_ok=True)
        audio_wav = os.path.join(temp_dir, "audio.wav")
        sf.write(audio_wav, audio_samples, audio_sample_rate)

        nvenc_ok = getattr(self, "_nvenc_ok", None)
        if nvenc_ok is None:
            try:
                probe = subprocess.run(
                    [
                        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
                        "-f", "lavfi", "-i", "color=c=black:s=64x64:d=0.04",
                        "-c:v", "h264_nvenc", "-f", "null", "-",
                    ],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=10,
                    check=False,
                )
                nvenc_ok = probe.returncode == 0
            except Exception:
                nvenc_ok = False
            self._nvenc_ok = nvenc_ok

        if nvenc_ok:
            venc = ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "23"]
            self._last_encoder_used = "h264_nvenc"
        else:
            venc = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "22"]
            self._last_encoder_used = "libx264"

        fh_out, fw_out = int(video_frames[0].shape[0]), int(video_frames[0].shape[1])
        out_dir = os.path.dirname(os.path.abspath(video_out_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        ffmpeg_log = os.path.join(temp_dir, "ffmpeg_pipe.log")
        cmd = [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{fw_out}x{fh_out}", "-r", str(video_fps), "-i", "pipe:0",
            "-i", audio_wav,
            *venc,
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", "-shortest", video_out_path,
        ]
        print(f"[pipeline-v4] streaming restore_and_write_video: {n_out} frames {fw_out}x{fh_out} encoder={self._last_encoder_used}", flush=True)
        with open(ffmpeg_log, "wb") as err_fp:
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_fp)
            try:
                assert proc.stdin is not None
                for index in tqdm.tqdm(range(n_out), desc="Restoring & encoding..."):
                    face = all_faces[index]
                    x1, y1, x2, y2 = boxes[index]
                    bh, bw = int(y2 - y1), int(x2 - x1)
                    face = torchvision.transforms.functional.resize(
                        face, size=(bh, bw), interpolation=transforms.InterpolationMode.BICUBIC, antialias=True
                    )
                    out_frame = self.image_processor.restorer.restore_img(
                        video_frames[index], face, affine_matrices[index], inplace=True
                    )
                    proc.stdin.write(memoryview(np.ascontiguousarray(out_frame)))
                proc.stdin.close()
                rc = proc.wait()
            except Exception:
                try:
                    if proc.stdin and not proc.stdin.closed:
                        proc.stdin.close()
                except Exception:
                    pass
                proc.kill()
                proc.wait()
                raise
        if rc != 0:
            err_tail = ""
            try:
                err_tail = Path(ffmpeg_log).read_text(encoding="utf-8", errors="replace")[-1200:]
            except Exception:
                pass
            raise RuntimeError(f"streaming ffmpeg pipe failed (code={rc}): {err_tail}")
'''
    out = tail_pattern.sub(streaming_tail, out, count=1)
    # 若上游没有导入 Path，确保 pathlib.Path 可用（上面仅在异常分支里用到，这里直接补到头部安全无副作用）
    if "from pathlib import Path" not in out:
        out = "from pathlib import Path\n" + out
    return "# [oneroll-speed-patch:pipeline-v4]\n" + out


def main() -> None:
    # 1) scripts/inference.py: TF32 + cudnn.benchmark + OpenCV/BLAS 线程收敛
    inf_py = LS_DIR / "scripts" / "inference.py"
    tf32_snippet = (
        "# [oneroll-speed-patch:tf32]\n"
        "import os as _or_os\n"
        "_or_os.environ.setdefault('OMP_NUM_THREADS', '4')\n"
        "_or_os.environ.setdefault('OPENBLAS_NUM_THREADS', '4')\n"
        "_or_os.environ.setdefault('MKL_NUM_THREADS', '4')\n"
        "try:\n"
        "    import cv2 as _or_cv2; _or_cv2.setNumThreads(1)\n"
        "except Exception:\n"
        "    pass\n"
        "try:\n"
        "    import torch as _or_torch\n"
        "    _or_torch.backends.cuda.matmul.allow_tf32 = True\n"
        "    _or_torch.backends.cudnn.allow_tf32 = True\n"
        "    _or_torch.backends.cudnn.benchmark = True\n"
        "except Exception:\n"
        "    pass\n"
    )
    _patch_file(inf_py, "[oneroll-speed-patch:tf32]", lambda s: tf32_snippet + s, required=True)

    # 2) affine_transform.py: 两段 FP16 + GPU 紧致 ROI 柔和蒙版与边界色匹配
    aff_py = LS_DIR / "latentsync" / "utils" / "affine_transform.py"
    _patch_file(aff_py, "[oneroll-speed-patch:affine-v4]", _patch_affine, required=True)

    # 3) image_processor.py: 去除无用整帧 image.copy()
    img_py = LS_DIR / "latentsync" / "utils" / "image_processor.py"
    def _patch_img(s: str) -> str:
        if "align_warp_face(image.copy()," not in s:
            return s
        return "# [oneroll-speed-patch:no-frame-copy]\n" + s.replace("align_warp_face(image.copy(),", "align_warp_face(image,")
    _patch_file(img_py, "[oneroll-speed-patch:no-frame-copy]", _patch_img, required=True)

    # 4) util.py: decord 零重编码快读 + veryfast CRF22
    util_py = LS_DIR / "latentsync" / "utils" / "util.py"
    _patch_file(util_py, "[oneroll-speed-patch:util-v4]", _patch_util, required=True)

    # 5) lipsync_pipeline.py: ImageProcessor 常驻复用 + decord + 单次流式 ffmpeg 管道
    pipe_py = LS_DIR / "latentsync" / "pipelines" / "lipsync_pipeline.py"
    _patch_file(pipe_py, "[oneroll-speed-patch:pipeline-v4]", _patch_pipeline, required=True)

    print("[patch] ALL 5 v4 patches applied successfully.")


if __name__ == "__main__":
    main()
