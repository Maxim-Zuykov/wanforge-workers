#!/usr/bin/env bash
# Первичная настройка Ubuntu 22.04/24.04 VPS (1 vCPU / 2 GB RAM / 30 GB NVMe)
# Ставит swap 2 GB, Python venv, зависимости, systemd-сервис wanforge.service и открывает порт 3000.
set -euo pipefail

APP_DIR="/opt/wanforge"
API_PORT="3000"

echo "[1/6] Настройка 2 GB swap-файла для стабильной работы на 2 GB RAM..."
if [ ! -f /swapfile ]; then
  fallocate -l 2G /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

echo "[2/6] Установка системных пакетов (Python 3, venv, git, ufw, openssl)..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -y
apt-get install -y python3 python3-venv python3-pip git curl ufw openssl

echo "[3/6] Создание директории ${APP_DIR} и виртуального окружения..."
mkdir -p "${APP_DIR}"
cd "${APP_DIR}"
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install fastapi uvicorn[standard] httpx pydantic aiogram boto3 websockets redis

echo "[4/6] Генерация защищённого .env (права 600)..."
if [ ! -f "${APP_DIR}/.env" ]; then
  ADMIN_PASS="$(openssl rand -hex 16)"
  TOKEN_SEC="$(openssl rand -hex 32)"
  WEBHOOK_SEC="$(openssl rand -hex 24)"
  cat <<EOF > "${APP_DIR}/.env"
WANFORGE_APP_DIR=${APP_DIR}
ADMIN_USER=admin
ADMIN_PASSWORD=${ADMIN_PASS}
ADMIN_TOKEN_SECRET=${TOKEN_SEC}
WEBHOOK_SECRET=${WEBHOOK_SEC}
RUNPOD_API_KEY=
R2_BUCKET=ai-media-studio-assets
R2_ENDPOINT=https://<account-id>.r2.cloudflarestorage.com
R2_ACCESS_KEY_ID=
R2_SECRET_ACCESS_KEY=
TG_BOT_TOKEN=
ALLOWED_TG_IDS=
EOF
  chmod 600 "${APP_DIR}/.env"
  echo "============================================================"
  echo "СОХРАНИТЕ ПАРОЛЬ ПАНЕЛИ (показывается один раз):"
  echo "  ADMIN_USER:     admin"
  echo "  ADMIN_PASSWORD: ${ADMIN_PASS}"
  echo "============================================================"
fi

echo "[5/6] Установка systemd-сервиса wanforge.service на порту ${API_PORT}..."
cat <<EOF > /etc/systemd/system/wanforge.service
[Unit]
Description=WanForge Control Plane API (FastAPI + Hot-Update)
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=${APP_DIR}
EnvironmentFile=${APP_DIR}/.env
ExecStart=${APP_DIR}/.venv/bin/uvicorn api.main:app --host 0.0.0.0 --port ${API_PORT}
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable wanforge.service

echo "[6/6] Настройка фаервола UFW (SSH + порт ${API_PORT})..."
ufw allow OpenSSH
ufw allow ${API_PORT}/tcp
ufw --force enable

echo "ГОТОВО! Положите файлы проекта в ${APP_DIR} (через bootstrap_wan22_runpod.sh /opt/wanforge),"
echo "заполните ключи в ${APP_DIR}/.env и запустите: systemctl restart wanforge.service"
echo "Проверка: curl http://127.0.0.1:${API_PORT}/api/health"
