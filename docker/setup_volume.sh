#!/usr/bin/env bash
# Запускается ОДИН РАЗ на временном CPU/GPU поде с примонтированным Network Volume (vol_wan22_prod_01).
# Скачивает все базовые веса Wan 2.2 (fp8), ускоритель, VACE, FaceDetailer, Try-On и VLM на постоянный диск.
set -euo pipefail

export HF_HUB_ENABLE_HF_TRANSFER=1
VOL="/runpod-volume/models"

mkdir -p \
  "${VOL}/diffusion_models" \
  "${VOL}/text_encoders" \
  "${VOL}/vae" \
  "${VOL}/loras" \
  "${VOL}/ultralytics/bbox" \
  "${VOL}/sams" \
  "${VOL}/vlm" \
  "/runpod-volume/loras"

echo "[1/5] Wan 2.2 14B fp8_e4m3fn + VAE + UMT5-XXL fp8..."
huggingface-cli download Kijai/WanVideo_comfy \
  Wan2_2-I2V-A14B-HIGH_fp8_e4m3fn_scaled_KJ.safetensors \
  Wan2_2-I2V-A14B-LOW_fp8_e4m3fn_scaled_KJ.safetensors \
  Wan2_1_VAE_bf16.safetensors \
  umt5-xxl-enc-fp8_e4m3fn.safetensors \
  --local-dir "${VOL}/diffusion_models"

echo "[2/5] Accelerator LoRA (LightX2V 4-8 steps)..."
huggingface-cli download Kijai/WanVideo_comfy \
  Wan21_T2V_14B_lightx2v_cfg_step_distill_lora_rank32.safetensors \
  --local-dir "${VOL}/loras"

echo "[3/5] VACE Character Reference & FaceDetailer YOLO bbox..."
huggingface-cli download Kijai/WanVideo_comfy \
  Wan2_1-VACE_module_14B_fp8_e4m3fn.safetensors \
  --local-dir "${VOL}/diffusion_models"
curl -L -o "${VOL}/ultralytics/bbox/face_yolov8m.pt" \
  "https://huggingface.co/Bingsu/adetailer/resolve/main/face_yolov8m.pt"

echo "[4/5] Virtual Try-On (catvton) + Segment Anything (SAM)..."
curl -L -o "${VOL}/sams/sam_vit_b_01ec64.pth" \
  "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
huggingface-cli download zhengchong/CatVTON --local-dir "${VOL}/catvton"

echo "[5/5] Local VLM for Prompt Extend & LoRA Auto-Captioning (qwen25_vl_7b)..."
huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct --local-dir "${VOL}/vlm/qwen25_vl_7b"

echo "DONE: Network Volume готов (~150 GB). Можно подключать к Session Pod и LoRA Worker."
