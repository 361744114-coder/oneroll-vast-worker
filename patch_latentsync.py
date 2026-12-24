# -*- coding: utf-8 -*-
"""构建期对 /opt/LatentSync 自动打入核心加速补丁（对齐 5090 避坑文档）。

安全原则：所有补丁均做幂等检查；若上游代码结构变动则打印警告并跳过该项，不阻塞镜像构建。
"""
from __future__ import annotations

import os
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


def main() -> None:
    # 1) scripts/inference.py: 开启 TF32 / cudnn.benchmark / 限制 OpenCV 线程争抢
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
    _patch_file(
        inf_py,
        "[oneroll-speed-patch:tf32]",
        lambda s: tf32_snippet + s,
    )

    # 2) affine_transform.py: 拆开 CPU uint8 -> CUDA -> float16 两段转换（避免 CPU 软转 fp16 慢 32.5x）
    aff_py = LS_DIR / "latentsync" / "utils" / "affine_transform.py"
    _patch_file(
        aff_py,
        "[oneroll-speed-patch:two-step-fp16]",
        lambda s: (
            "# [oneroll-speed-patch:two-step-fp16]\n"
            + s.replace(
                ".to(device=self.device, dtype=self.dtype)",
                ".to(device=self.device).to(dtype=self.dtype)",
            ).replace(
                ".to(self.device, dtype=self.dtype)",
                ".to(self.device).to(dtype=self.dtype)",
            )
        ),
    )

    # 3) image_processor.py: 去除无用整帧 image.copy()
    img_py = LS_DIR / "latentsync" / "utils" / "image_processor.py"
    _patch_file(
        img_py,
        "[oneroll-speed-patch:no-frame-copy]",
        lambda s: (
            "# [oneroll-speed-patch:no-frame-copy]\n"
            + s.replace("align_warp_face(image.copy(),", "align_warp_face(image,")
        ),
    )

    print("[patch] done.")


if __name__ == "__main__":
    main()
