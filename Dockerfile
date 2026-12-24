# OneRoll Digital Human (LatentSync 1.5) - Vast.ai Serverless RTX 4090 v4 极速镜像
# 包含：
# - Launch Mode = Docker ENTRYPOINT（跳过 SSH 重打包）
# - 构建期预烘焙 InsightFace buffalo_l (det_10g.onnx + 2d106det.onnx) 消除首单 +587MB 现下耗时
# - patch_latentsync.py v4 全套 5090 移植加速补丁（GPU 紧致 ROI、两段 FP16、decord 跳过重编码、流式单次 ffmpeg 管道、ImageProcessor 常驻缓存）

FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-runtime

ARG DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    OMP_NUM_THREADS=4 \
    OPENBLAS_NUM_THREADS=4 \
    MKL_NUM_THREADS=4 \
    LATENTSYNC_DIR=/opt/LatentSync \
    MODEL_SERVER_HOST=127.0.0.1 \
    MODEL_SERVER_PORT=8000 \
    WORKER_PORT=3000 \
    MODEL_LOG_FILE=/var/log/oneroll_model_server.log \
    USE_PYWORKER=1 \
    ONEROLL_VAST_MOCK=0 \
    SERVERLESS=true

# build-essential 用于编译 insightface Cython 扩展，编译完成后清理 apt 缓存
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) 安装 Vast.ai PyWorker SDK 与高速模型下载器 hf_transfer
RUN pip3 install --no-cache-dir --upgrade pip \
    && pip3 install --no-cache-dir vastai huggingface_hub hf_transfer cython

# 2) 构建期预装 LatentSync 代码与依赖（适配 Python 3.11 / RTX 4090 CUDA 12.1 + cuDNN 9）
RUN git clone --depth 1 https://github.com/bytedance/LatentSync.git /opt/LatentSync \
    && grep -viE '^(--extra-index-url|torch|torchvision|torchaudio|onnxruntime|protobuf|mediapipe|huggingface-hub|gradio)([=<>!~ ]|$)' /opt/LatentSync/requirements.txt > /tmp/ls_req.txt \
    && pip3 install --no-cache-dir -r /tmp/ls_req.txt \
    && pip3 install --no-cache-dir mediapipe==0.10.21 onnxruntime-gpu==1.21.0 decord DeepCache kornia \
    && pip3 install --no-cache-dir --force-reinstall --no-deps onnx==1.16.2 protobuf==4.25.8 numpy==1.26.4 \
    && rm -f /tmp/ls_req.txt

# 3) 构建期预下载 InsightFace buffalo_l（detection + landmark_2d_106），消除首单现下 +587MB 耗时
RUN cd /opt/LatentSync && python3 -c "from insightface.app import FaceAnalysis; app = FaceAnalysis(allowed_modules=['detection', 'landmark_2d_106'], root='checkpoints/auxiliary', providers=['CPUExecutionProvider']); import pathlib; base = pathlib.Path('checkpoints/auxiliary/models/buffalo_l'); assert (base / 'det_10g.onnx').is_file() and (base / '2d106det.onnx').is_file(), f'missing buffalo_l in {base}'; print('BUFFALO_L_OK', [p.name for p in base.glob('*.onnx')])"

COPY patch_latentsync.py model_server.py pyworker.py start_worker.sh /app/
RUN python3 /app/patch_latentsync.py \
    && sed -i 's/\r$//' /app/start_worker.sh \
    && chmod +x /app/start_worker.sh \
    && PYTHONPATH=/opt/LatentSync python3 -c "import numpy as np, torch, onnxruntime, insightface, mediapipe, diffusers, transformers, decord, vastai; from latentsync.utils.affine_transform import AlignRestore; from latentsync.utils.util import read_video; from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline; r = AlignRestore(resolution=256, device='cpu', dtype=torch.float32); img = np.zeros((1920, 1080, 3), dtype=np.uint8); face = torch.zeros((3, 280, 210), dtype=torch.float32); aff = torch.tensor([[[1.0, 0.0, -100.0], [0.0, 1.0, -200.0]]], dtype=torch.float32); out = r.restore_img(img, face, aff, inplace=True); assert out.shape == (1920, 1080, 3) and out.dtype == np.uint8; print('V4_IMPORTS_AND_ROI_OK torch=', torch.__version__, 'ort=', onnxruntime.__version__, 'providers=', onnxruntime.get_available_providers())"

EXPOSE 3000 8000

ENTRYPOINT ["/app/start_worker.sh"]
