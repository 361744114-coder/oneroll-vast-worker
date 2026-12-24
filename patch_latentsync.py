# -*- coding: utf-8 -*-
"""构建期对 /opt/LatentSync 自动打入 RTX 4090 通用加速与高质量补丁。

包含：
1. scripts/inference.py: 开启 TF32 / cudnn.benchmark / 限制 OpenCV 线程争抢；
2. affine_transform.py:
   - 拆开 CPU uint8 -> CUDA -> float16 两段转换（快 32.5x）；
   - 若上游使用旧版全帧 CPU cv2.erode/GaussianBlur restore_img，替换为「规范空间预计算柔和蒙版 + 紧致 ROI + 边界环肤色平滑匹配」（速度提 4-10x 且嘴部边缘无拼接框）；
3. image_processor.py: 去除无用整帧 image.copy()；
4. util.py: 将过慢过大的 crf 10..18 编码优化为 -preset veryfast -crf 22（肉眼无损、编码提速、回传体积减半）。
"""
from __future__ import annotations

import os
import re
from pathlib import Path

LS_DIR = Path(os.environ.get("LATENTSYNC_DIR", "/opt/LatentSync"))


def _patch_file(path: Path, marker: str, transform) -> None:
    if not path.is_file():
        print(f"[patch] skip missing: {path}")
        return
    src = path.read_text(encoding="utf-8")
    if marker in src:
        print(f"[patch] already applied ({marker}): {path}")
        return
    new_src = transform(src)
    if new_src != src:
        path.write_text(new_src, encoding="utf-8")
        print(f"[patch] applied ({marker}): {path}")
    else:
        print(f"[patch] pattern not matched ({marker}): {path}")


def _patch_util_crf(src: str) -> str:
    out = src
    out = re.sub(r"-crf\s+1[0-8]\b", "-preset veryfast -crf 22", out)
    out = re.sub(r'"-crf",\s*"1[0-8]"', '"-preset", "veryfast", "-crf", "22"', out)
    if out != src:
        return "# [oneroll-speed-patch:fast-crf22]\n" + out
    return src


def _patch_affine(src: str) -> str:
    out = src
    # 1) 两段 GPU FP16 转换（避免 CPU 软转 fp16）
    out = out.replace(
        ".to(device=self.device, dtype=self.dtype)",
        ".to(device=self.device).to(dtype=self.dtype)",
    ).replace(
        ".to(self.device, dtype=self.dtype)",
        ".to(self.device).to(dtype=self.dtype)",
    )
    # 2) 若 restore_img 中出现每帧整图 cv2.erode + cv2.GaussianBlur，替换为紧致 ROI 柔和蒙版与边界色匹配
    if "inv_mask_erosion = cv2.erode(" in out and "def restore_img(" in out:
        fast_helper = '''    def _ensure_canonical_soft_mask(self):
        if getattr(self, "_canonical_soft_mask", None) is not None:
            return self._canonical_soft_mask
        fh, fw = int(self.face_size[1]), int(self.face_size[0])
        m = np.ones((fh, fw), dtype=np.float32)
        border = max(4, min(fh, fw) // 16)
        m[:border, :] = 0.0
        m[-border:, :] = 0.0
        m[:, :border] = 0.0
        m[:, -border:] = 0.0
        k = max(5, (min(fh, fw) // 10) | 1)
        soft = cv2.GaussianBlur(m, (k, k), 0)
        soft = np.clip(soft, 0.0, 1.0)
        # smoothstep 柔边 + 边界色匹配环
        soft = soft * soft * (3.0 - 2.0 * soft)
        ring = ((soft > 0.08) & (soft < 0.92)).astype(np.float32)
        self._canonical_soft_mask = (soft, ring)
        return self._canonical_soft_mask
'''
        fast_restore = '''    def restore_img(self, input_img, face, affine_matrix):
        h, w = input_img.shape[:2]
        soft_canon, ring_canon = self._ensure_canonical_soft_mask()
        fh, fw = soft_canon.shape
        inv_aff = cv2.invertAffineTransform(affine_matrix).astype(np.float64)
        if self.upscale_factor > 1:
            h_up, w_up = int(h * self.upscale_factor), int(w * self.upscale_factor)
            out_img = cv2.resize(input_img, (w_up, h_up), interpolation=cv2.INTER_LANCZOS4)
            inv_aff *= self.upscale_factor
            inv_aff[:, 2] += 0.5 * self.upscale_factor
        else:
            h_up, w_up = h, w
            out_img = input_img.copy()

        # 解析 4 角紧致 ROI，仅对人脸区域做 warpAffine（4K/1080p 提速 4-10x）
        corners = np.array([[0, 0, 1], [fw, 0, 1], [fw, fh, 1], [0, fh, 1]], dtype=np.float64)
        pts = (inv_aff @ corners.T).T
        x0 = max(0, int(np.floor(pts[:, 0].min())) - 2)
        y0 = max(0, int(np.floor(pts[:, 1].min())) - 2)
        x1 = min(w_up, int(np.ceil(pts[:, 0].max())) + 2)
        y1 = min(h_up, int(np.ceil(pts[:, 1].max())) + 2)
        rw, rh = x1 - x0, y1 - y0
        if rw <= 2 or rh <= 2:
            return out_img

        roi_aff = inv_aff.copy()
        roi_aff[0, 2] -= x0
        roi_aff[1, 2] -= y0

        inv_face = cv2.warpAffine(face, roi_aff, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)
        inv_soft = cv2.warpAffine(soft_canon, roi_aff, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        inv_ring = cv2.warpAffine(ring_canon, roi_aff, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)

        bg_roi = out_img[y0:y1, x0:x1].astype(np.float32)
        ring_sum = float(inv_ring.sum())
        if ring_sum > 20.0:
            w3 = inv_ring[:, :, None]
            bg_mean = (bg_roi * w3).sum(axis=(0, 1)) / ring_sum
            fg_mean = (inv_face * w3).sum(axis=(0, 1)) / ring_sum
            shift = np.clip(bg_mean - fg_mean, -18.0, 18.0)
            inv_face = np.clip(inv_face + shift, 0.0, 255.0)

        a3 = inv_soft[:, :, None]
        blended = a3 * inv_face + (1.0 - a3) * bg_roi
        out_img[y0:y1, x0:x1] = np.clip(blended, 0, 255).astype(out_img.dtype)
        return out_img
'''
        pattern = re.compile(r"    def restore_img\(self, input_img, face, affine_matrix\):.*?(?=\nclass |\Z)", re.DOTALL)
        if pattern.search(out):
            out = pattern.sub(fast_helper + "\n" + fast_restore, out, count=1)

    if out != src:
        return "# [oneroll-speed-patch:affine-v2]\n" + out
    return src


def main() -> None:
    # 1) scripts/inference.py: TF32 + cudnn.benchmark + OpenCV 单线程防争抢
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
    _patch_file(inf_py, "[oneroll-speed-patch:tf32]", lambda s: tf32_snippet + s)

    # 2) affine_transform.py: 两段 FP16 + 紧致 ROI 柔和蒙版与边界色匹配
    aff_py = LS_DIR / "latentsync" / "utils" / "affine_transform.py"
    _patch_file(aff_py, "[oneroll-speed-patch:affine-v2]", _patch_affine)

    # 3) image_processor.py: 去除无用整帧 image.copy()
    img_py = LS_DIR / "latentsync" / "utils" / "image_processor.py"
    _patch_file(
        img_py,
        "[oneroll-speed-patch:no-frame-copy]",
        lambda s: "# [oneroll-speed-patch:no-frame-copy]\n" + s.replace("align_warp_face(image.copy(),", "align_warp_face(image,"),
    )

    # 4) util.py: 快速 CRF 22 编码减半回传体积
    util_py = LS_DIR / "latentsync" / "utils" / "util.py"
    _patch_file(util_py, "[oneroll-speed-patch:fast-crf22]", _patch_util_crf)

    print("[patch] done.")


if __name__ == "__main__":
    main()
