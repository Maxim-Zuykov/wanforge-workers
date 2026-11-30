#!/usr/bin/env bash
set -euo pipefail

VOLUME_ROOT="${VOLUME_ROOT:-/runpod-volume}"
COMFY_DIR="/opt/ComfyUI"
COMFY_PORT="${COMFY_PORT:-8188}"

echo "[BOOT] Verifying Network Volume at ${VOLUME_ROOT}..."
mkdir -p "${VOLUME_ROOT}/models" "${VOLUME_ROOT}/loras" "${VOLUME_ROOT}/output" "${VOLUME_ROOT}/vlm"

# Быстрый симлинк папки пользовательских LoRA, чтобы свежие .safetensors после обучения были видны сразу
rm -rf "${COMFY_DIR}/models/loras/user_loras"
ln -sfn "${VOLUME_ROOT}/loras" "${COMFY_DIR}/models/loras/user_loras"

# Запуск Watchdog в фоне (авто-уничтожение после 10 мин простоя)
python3 /opt/worker/watchdog.py &
WATCHDOG_PID=$!

# Запуск Headless ComfyUI без браузера, оптимизация под 32 GB VRAM
cd "${COMFY_DIR}"
python3 main.py \
  --listen 0.0.0.0 \
  --port "${COMFY_PORT}" \
  --disable-auto-launch \
  --output-directory "${VOLUME_ROOT}/output" \
  --highvram \
  --use-sage-attention &
COMFY_PID=$!

cleanup() {
  echo "[SHUTDOWN] Forwarding SIGTERM to ComfyUI & Watchdog..."
  kill -TERM "${COMFY_PID}" "${WATCHDOG_PID}" 2>/dev/null || true
  wait
}
trap cleanup SIGTERM SIGINT

wait -n "${COMFY_PID}" "${WATCHDOG_PID}"
exit $?
