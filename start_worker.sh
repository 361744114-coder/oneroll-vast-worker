#!/usr/bin/env bash
set -euo pipefail

export MODEL_SERVER_HOST="${MODEL_SERVER_HOST:-127.0.0.1}"
export MODEL_SERVER_PORT="${MODEL_SERVER_PORT:-8000}"
export MODEL_LOG_FILE="${MODEL_LOG_FILE:-/var/log/oneroll_model_server.log}"
export WORKER_PORT="${WORKER_PORT:-3000}"
export USE_PYWORKER="${USE_PYWORKER:-1}"

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
mkdir -p "$(dirname "$MODEL_LOG_FILE")"

echo "[start_worker] starting model_server.py on ${MODEL_SERVER_HOST}:${MODEL_SERVER_PORT} ..."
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
  echo "[start_worker] launching Vast.ai PyWorker ..."
  exec python3 "${APP_DIR}/pyworker.py"
else
  echo "[start_worker] USE_PYWORKER=0, running standalone model_server (PID=${SERVER_PID})."
  wait "$SERVER_PID"
fi
