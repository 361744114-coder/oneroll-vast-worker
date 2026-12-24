# OneRoll Digital Human (LatentSync 1.5) - Vast.ai Serverless RTX 4090 极速冷启正式镜像
# 使用 Launch Mode = Docker ENTRYPOINT，彻底跳过 Vast.ai 现场重打包 SSH 层（省 5-8 分钟）
# 以及运行时 apt / git clone / pip install（省 2-3 分钟）。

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

COPY patch_latentsync.py model_server.py pyworker.py start_worker.sh /app/
RUN python3 /app/patch_latentsync.py \
    && sed -i 's/\r$//' /app/start_worker.sh \
    && chmod +x /app/start_worker.sh \
    && python3 -c "import torch, onnxruntime, insightface, mediapipe, diffusers, transformers, decord, vastai; print('IMPORTS_OK torch=', torch.__version__, 'ort=', onnxruntime.__version__)"

EXPOSE 3000 8000

ENTRYPOINT ["/app/start_worker.sh"]
