# OneRoll Digital Human (LatentSync 1.5) - Vast.ai Serverless 极速冷启正式镜像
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

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    ffmpeg \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# 1) 安装 Vast.ai PyWorker SDK 与高速模型下载器 hf_transfer
RUN pip3 install --no-cache-dir --upgrade pip \
    && pip3 install --no-cache-dir vastai huggingface_hub hf_transfer

# 2) 构建期预装 LatentSync 代码与依赖（锁死 protobuf==4.25.8 与 onnxruntime-gpu）
RUN git clone --depth 1 https://github.com/bytedance/LatentSync.git /opt/LatentSync \
    && grep -viE '^(torch|torchvision|torchaudio|onnxruntime|protobuf)([=<>!~ ]|$)' /opt/LatentSync/requirements.txt > /tmp/ls_req.txt \
    && pip3 install --no-cache-dir -r /tmp/ls_req.txt \
    && pip3 install --no-cache-dir onnxruntime-gpu decord DeepCache kornia \
    && pip3 install --no-cache-dir --force-reinstall --no-deps protobuf==4.25.8 \
    && rm -f /tmp/ls_req.txt

COPY patch_latentsync.py model_server.py pyworker.py start_worker.sh /app/
RUN python3 /app/patch_latentsync.py \
    && sed -i 's/\r$//' /app/start_worker.sh \
    && chmod +x /app/start_worker.sh

EXPOSE 3000 8000

ENTRYPOINT ["/app/start_worker.sh"]
