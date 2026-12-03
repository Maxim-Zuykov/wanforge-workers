#!/usr/bin/env bash
set -euo pipefail

COMFY_DIR="/opt/ComfyUI"
COMFY_PORT="${COMFY_PORT:-8188}"

if [ ! -d "/runpod-volume/models" ] && [ -d "/workspace/models" ]; then
  ln -sfn /workspace /runpod-volume
fi
VOLUME_ROOT="${VOLUME_ROOT:-/runpod-volume}"

echo "[BOOT] Verifying model storage at ${VOLUME_ROOT}..."
mkdir -p "${VOLUME_ROOT}/loras" /tmp/comfy_output /tmp/hf_cache /tmp/xdg_cache /tmp/local_models
export HF_HOME="/tmp/hf_cache"
export XDG_CACHE_HOME="/tmp/xdg_cache"
export HF_HUB_ENABLE_HF_TRANSFER=1

mkdir -p "${COMFY_DIR}/models/loras"
rm -rf "${COMFY_DIR}/models/loras/user_loras"
mkdir -p "/tmp/local_models/loras/user_loras"
ln -sfn "/tmp/local_models/loras/user_loras" "${COMFY_DIR}/models/loras/user_loras"

python3 - << 'PY_LORA_SYNC'
import os
from pathlib import Path
dst_dir = Path("/tmp/local_models/loras/user_loras")
vol_dir = Path(os.getenv("VOLUME_ROOT", "/runpod-volume")) / "loras"
if vol_dir.exists():
    for f in vol_dir.glob("*.safetensors"):
        t = dst_dir / f.name
        if not t.exists():
            try:
                t.symlink_to(f)
            except Exception:
                pass
bucket, endpoint = os.getenv("R2_BUCKET", ""), os.getenv("R2_ENDPOINT", "")
ak, sk = os.getenv("R2_ACCESS_KEY_ID", ""), os.getenv("R2_SECRET_ACCESS_KEY", "")
if bucket and endpoint and ak and sk:
    try:
        import boto3
        s3 = boto3.client("s3", endpoint_url=endpoint, aws_access_key_id=ak, aws_secret_access_key=sk)
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix="loras/"):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                if not key.endswith(".safetensors"):
                    continue
                name = Path(key).name
                dst = dst_dir / name
                if dst.is_symlink():
                    dst.unlink()
                if not dst.exists() or dst.stat().st_size != obj.get("Size", -1):
                    print(f"[STAGE] Downloading LoRA from R2: {name}...", flush=True)
                    s3.download_file(bucket, key, str(dst))
    except Exception as exc:
        print(f"[STAGE] R2 LoRA sync skipped ({exc})", flush=True)
PY_LORA_SYNC
mkdir -p "${VOLUME_ROOT}/models/catvton" "${VOLUME_ROOT}/models/grounding-dino"
rm -rf "${COMFY_DIR}/models/CatVTON" "${COMFY_DIR}/models/grounding-dino"
ln -sfn "${VOLUME_ROOT}/models/catvton" "${COMFY_DIR}/models/CatVTON"
ln -sfn "${VOLUME_ROOT}/models/grounding-dino" "${COMFY_DIR}/models/grounding-dino"

python3 - << 'PY_VTON'
import os
from pathlib import Path
cat_dir = Path(os.getenv("VOLUME_ROOT", "/runpod-volume")) / "models/catvton"
try:
    from huggingface_hub import snapshot_download
    if not (cat_dir / "stable-diffusion-inpainting/unet/config.json").exists():
        print("[STAGE] Downloading stable-diffusion-inpainting for CatVTON...", flush=True)
        snapshot_download("booksforcharlie/stable-diffusion-inpainting", local_dir=str(cat_dir / "stable-diffusion-inpainting"), allow_patterns=["*.json", "scheduler/*", "unet/*"])
    if not (cat_dir / "sd-vae-ft-mse/config.json").exists():
        print("[STAGE] Downloading sd-vae-ft-mse for CatVTON...", flush=True)
        snapshot_download("stabilityai/sd-vae-ft-mse", local_dir=str(cat_dir / "sd-vae-ft-mse"))
except Exception as exc:
    print(f"[STAGE] CatVTON base check skipped ({exc})", flush=True)
PY_VTON

python3 - << 'PY'
import os, shutil, time
from pathlib import Path

local = Path("/tmp/local_models")
probe = Path(os.getenv("VOLUME_ROOT", "/runpod-volume")) / "models/vae/Wan2_1_VAE_bf16.safetensors"
speed_mb_s = 999.0
if probe.exists():
    t0 = time.monotonic()
    with probe.open("rb") as f:
        data = f.read(32 * 1024 * 1024)
    dt = max(time.monotonic() - t0, 0.01)
    speed_mb_s = (len(data) / (1024 * 1024)) / dt
    print(f"[STAGE] Volume read speed: {speed_mb_s:.1f} MB/s", flush=True)

free_gb = shutil.disk_usage("/tmp").free / (1024**3)
print(f"[STAGE] /tmp free NVMe: {free_gb:.1f} GB", flush=True)

if speed_mb_s < 150.0 and free_gb >= 42.0:
    try:
        from huggingface_hub import hf_hub_download
        files = [
            ("Kijai/WanVideo_comfy", "Wan2_1_VAE_bf16.safetensors", "vae"),
            ("Kijai/WanVideo_comfy", "umt5-xxl-enc-fp8_e4m3fn.safetensors", "text_encoders"),
            ("Kijai/WanVideo_comfy", "LoRAs/Wan22_Lightx2v/Wan_2_2_I2V_A14B_HIGH_lightx2v_4step_lora_260412_rank_64_fp16.safetensors", "loras"),
            ("Kijai/WanVideo_comfy", "LoRAs/Wan22_Lightx2v/Wan_2_2_I2V_A14B_LOW_lightx2v_4step_lora_260412_rank_64_fp16.safetensors", "loras"),
            ("Kijai/WanVideo_comfy_fp8_scaled", "I2V/Wan2_2-I2V-A14B-HIGH_fp8_e4m3fn_scaled_KJ.safetensors", "diffusion_models"),
            ("Kijai/WanVideo_comfy_fp8_scaled", "I2V/Wan2_2-I2V-A14B-LOW_fp8_e4m3fn_scaled_KJ.safetensors", "diffusion_models"),
        ]
        t_all = time.monotonic()
        for repo_id, filename, sub in files:
            dst_dir = local / sub
            dst_dir.mkdir(parents=True, exist_ok=True)
            dst = dst_dir / Path(filename).name
            if dst.exists() and dst.stat().st_size > 1000:
                continue
            t_f = time.monotonic()
            print(f"[STAGE] Downloading {dst.name} to NVMe...", flush=True)
            tmp_dl = hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(local / ".dl"))
            shutil.move(tmp_dl, dst)
            print(f"[STAGE] Ready {dst.name} in {time.monotonic()-t_f:.1f}s", flush=True)
        shutil.rmtree(local / ".dl", ignore_errors=True)
        print(f"[STAGE] All NVMe weights staged in {time.monotonic()-t_all:.1f}s", flush=True)
    except Exception as exc:
        print(f"[STAGE] Fallback to volume ({exc})", flush=True)
else:
    print("[STAGE] Skipping NVMe staging", flush=True)
PY

python3 /opt/worker/watchdog.py &
WATCHDOG_PID=$!

cd "${COMFY_DIR}"
python3 main.py   --listen 0.0.0.0   --port "${COMFY_PORT}"   --disable-auto-launch   --output-directory /tmp/comfy_output &
COMFY_PID=$!

cleanup() {
  echo "[SHUTDOWN] Forwarding SIGTERM to ComfyUI & Watchdog..."
  kill -TERM "${COMFY_PID}" "${WATCHDOG_PID}" 2>/dev/null || true
  wait
}
trap cleanup SIGTERM SIGINT

wait -n "${COMFY_PID}" "${WATCHDOG_PID}"
exit $?
