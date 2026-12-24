#!/usr/bin/env bash
set -euo pipefail

export MODEL_SERVER_HOST="${MODEL_SERVER_HOST:-127.0.0.1}"
export MODEL_SERVER_PORT="${MODEL_SERVER_PORT:-8000}"
export MODEL_LOG_FILE="${MODEL_LOG_FILE:-/var/log/oneroll_model_server.log}"
export WORKER_PORT="${WORKER_PORT:-3000}"
export USE_PYWORKER="${USE_PYWORKER:-1}"
export LATENTSYNC_DIR="${LATENTSYNC_DIR:-/opt/LatentSync}"
export ONEROLL_VAST_MOCK="${ONEROLL_VAST_MOCK:-0}"
export ONEROLL_WARM_RUNNER="${ONEROLL_WARM_RUNNER:-1}"
export HF_HUB_ENABLE_HF_TRANSFER="${HF_HUB_ENABLE_HF_TRANSFER:-1}"

# 前置 nvidia/*/lib 到 LD_LIBRARY_PATH，确保 onnxruntime-gpu 走 CUDAExecutionProvider（不退回 CPU）
NV_LIBS="$(python3 -c 'import glob, site; paths=[]; [paths.extend(glob.glob(p + "/nvidia/*/lib")) for p in site.getsitepackages()]; print(":".join(paths))' 2>/dev/null || true)"
if [[ -n "$NV_LIBS" ]]; then
  export LD_LIBRARY_PATH="${NV_LIBS}:${LD_LIBRARY_PATH:-}"
fi

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$(dirname "$MODEL_LOG_FILE")"

# 预拉 LatentSync 1.5 主权重 + sd-vae-ft-mse 权重（hf_transfer 满速 ~15-35s，彻底消除首单现下 VAE 等待）
if [[ "$ONEROLL_VAST_MOCK" != "1" ]]; then
  mkdir -p "${LATENTSYNC_DIR}/checkpoints"
  if [[ ! -f "${LATENTSYNC_DIR}/checkpoints/latentsync_unet.pt" ]]; then
    HF_REPO="${LATENTSYNC_HF_REPO:-ByteDance/LatentSync-1.5}"
    echo "[start_worker] downloading ${HF_REPO} checkpoints with hf_transfer ..."
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='${HF_REPO}', local_dir='${LATENTSYNC_DIR}/checkpoints', allow_patterns=['latentsync_unet.pt', 'whisper/*', 'config.json'])"
  fi
  if [[ ! -f "${LATENTSYNC_DIR}/checkpoints/sd-vae-ft-mse/config.json" ]]; then
    echo "[start_worker] downloading stabilityai/sd-vae-ft-mse with hf_transfer ..."
    python3 -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='stabilityai/sd-vae-ft-mse', local_dir='${LATENTSYNC_DIR}/checkpoints/sd-vae-ft-mse', allow_patterns=['config.json', 'diffusion_pytorch_model.safetensors'])"
  fi
fi

echo "[start_worker] starting model_server.py on ${MODEL_SERVER_HOST}:${MODEL_SERVER_PORT} (mock=${ONEROLL_VAST_MOCK}, warm=${ONEROLL_WARM_RUNNER}) ..."
python3 "${APP_DIR}/model_server.py" >> "$MODEL_LOG_FILE" 2>&1 &
SERVER_PID=$!

cleanup() {
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" || true
  fi
}
trap cleanup EXIT

echo "[start_worker] waiting for /health ..."
for i in $(seq 1 120); do
  if curl -fsS "http://${MODEL_SERVER_HOST}:${MODEL_SERVER_PORT}/health" >/dev/null 2>&1; then
    echo "[start_worker] model_server is healthy."
    break
  fi
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[start_worker] model_server exited early. Tail of log:"
    tail -n 50 "$MODEL_LOG_FILE" || true
    exit 1
  fi
  sleep 2
done

if [[ "$USE_PYWORKER" == "1" ]]; then
  echo "[start_worker] launching Vast.ai PyWorker on WORKER_PORT=${WORKER_PORT} ..."
  exec python3 "${APP_DIR}/pyworker.py"
else
  echo "[start_worker] USE_PYWORKER=0, running standalone model_server (PID=${SERVER_PID})."
  wait "$SERVER_PID"
fi
