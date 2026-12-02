#!/usr/bin/env bash
set -euo pipefail

COMFY_DIR="/opt/ComfyUI"
COMFY_PORT="${COMFY_PORT:-8188}"

if [ ! -d "/runpod-volume/models" ] && [ -d "/workspace/models" ]; then
  ln -sfn /workspace /runpod-volume
fi
VOLUME_ROOT="${VOLUME_ROOT:-/runpod-volume}"

echo "[BOOT] Verifying model storage at ${VOLUME_ROOT}..."
mkdir -p "${VOLUME_ROOT}/loras" /tmp/comfy_output /tmp/hf_cache /tmp/xdg_cache
export HF_HOME="/tmp/hf_cache"
export XDG_CACHE_HOME="/tmp/xdg_cache"

mkdir -p "${COMFY_DIR}/models/loras"
rm -rf "${COMFY_DIR}/models/loras/user_loras"
ln -sfn "${VOLUME_ROOT}/loras" "${COMFY_DIR}/models/loras/user_loras"

python3 /opt/worker/watchdog.py &
WATCHDOG_PID=$!

cd "${COMFY_DIR}"
python3 main.py \
  --listen 0.0.0.0 \
  --port "${COMFY_PORT}" \
  --disable-auto-launch \
  --output-directory /tmp/comfy_output &
COMFY_PID=$!

cleanup() {
  echo "[SHUTDOWN] Forwarding SIGTERM to ComfyUI & Watchdog..."
  kill -TERM "${COMFY_PID}" "${WATCHDOG_PID}" 2>/dev/null || true
  wait
}
trap cleanup SIGTERM SIGINT

wait -n "${COMFY_PID}" "${WATCHDOG_PID}"
exit $?
