#!/usr/bin/env bash
# OneRoll Vast.ai Serverless - 路径 A 免 Docker 启动引导脚本
# 可直接粘贴到 Vast.ai Serverless Template 的 On-start script 中执行。
#
# 常用环境变量：
#   ONEROLL_CODE_BASE_URL : 可选，包含 model_server.py / pyworker.py / start_worker.sh 的 HTTP 目录地址
#   ONEROLL_VAST_MOCK     : 1 = Mock 自测模式（不装 LatentSync，最快验证链路）；0 = 真实推理
#   INSTALL_LATENTSYNC    : 1 = 自动拉取并安装 bytedance/LatentSync 仓库依赖
#   LATENTSYNC_CKPT_URL   : 可选，权重直链（未在持久化卷中时自动下载）
#   LATENTSYNC_DIR        : 默认 /opt/LatentSync
set -euo pipefail

APP_DIR="${APP_DIR:-/app}"
export LATENTSYNC_DIR="${LATENTSYNC_DIR:-/opt/LatentSync}"
export ONEROLL_VAST_MOCK="${ONEROLL_VAST_MOCK:-1}"
INSTALL_LATENTSYNC="${INSTALL_LATENTSYNC:-0}"
CODE_BASE_URL="${ONEROLL_CODE_BASE_URL:-}"

mkdir -p "$APP_DIR"

echo "[bootstrap] checking system dependencies..."
if command -v apt-get >/dev/null 2>&1; then
  MISSING_PKGS=""
  command -v ffmpeg >/dev/null 2>&1 || MISSING_PKGS="$MISSING_PKGS ffmpeg"
  command -v git >/dev/null 2>&1 || MISSING_PKGS="$MISSING_PKGS git"
  command -v curl >/dev/null 2>&1 || MISSING_PKGS="$MISSING_PKGS curl"
  if [[ -n "$MISSING_PKGS" ]]; then
    export DEBIAN_FRONTEND=noninteractive
    apt-get update -qq
    # shellcheck disable=SC2086
    apt-get install -y --no-install-recommends $MISSING_PKGS libgl1 libglib2.0-0
  fi
fi

echo "[bootstrap] checking Python vastai SDK..."
python3 -c "import vastai" >/dev/null 2>&1 || pip3 install --no-cache-dir -q vastai

if [[ -n "$CODE_BASE_URL" ]]; then
  BASE="${CODE_BASE_URL%/}"
  echo "[bootstrap] fetching OneRoll worker files from ${BASE} ..."
  curl -fsSL --retry 5 --retry-delay 2 --retry-all-errors "${BASE}/model_server.py" -o "${APP_DIR}/model_server.py"
  curl -fsSL --retry 5 --retry-delay 2 --retry-all-errors "${BASE}/pyworker.py" -o "${APP_DIR}/pyworker.py"
  curl -fsSL --retry 5 --retry-delay 2 --retry-all-errors "${BASE}/start_worker.sh" -o "${APP_DIR}/start_worker.sh"
fi

for f in model_server.py pyworker.py start_worker.sh; do
  if [[ ! -f "${APP_DIR}/${f}" ]]; then
    echo "[bootstrap] ERROR: missing ${APP_DIR}/${f}. Set ONEROLL_CODE_BASE_URL or copy files into ${APP_DIR}." >&2
    exit 1
  fi
done

sed -i 's/\r$//' "${APP_DIR}/start_worker.sh"
chmod +x "${APP_DIR}/start_worker.sh"

if [[ "$INSTALL_LATENTSYNC" == "1" && ! -d "$LATENTSYNC_DIR" ]]; then
  echo "[bootstrap] cloning LatentSync to ${LATENTSYNC_DIR} ..."
  git clone --depth 1 https://github.com/bytedance/LatentSync.git "$LATENTSYNC_DIR"
  pip3 install --no-cache-dir -r "${LATENTSYNC_DIR}/requirements.txt"
fi

if [[ -n "${LATENTSYNC_CKPT_URL:-}" && ! -f "${LATENTSYNC_DIR}/checkpoints/latentsync_unet.pt" ]]; then
  echo "[bootstrap] downloading LatentSync checkpoint ..."
  mkdir -p "${LATENTSYNC_DIR}/checkpoints"
  curl -fsSL "$LATENTSYNC_CKPT_URL" -o "${LATENTSYNC_DIR}/checkpoints/latentsync_unet.pt"
fi

echo "[bootstrap] launching start_worker.sh (ONEROLL_VAST_MOCK=${ONEROLL_VAST_MOCK}) ..."
exec "${APP_DIR}/start_worker.sh"
