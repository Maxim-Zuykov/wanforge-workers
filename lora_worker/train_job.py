"""One-off LoRA Training Worker:
1) Download 10-20 photos from R2
2) Auto-caption via local VLM with trigger word (sks_char01)
3) Cache latents & train Musubi Tuner (1200 steps)
4) Persist .safetensors to /runpod-volume/loras & R2
5) Send HMAC webhook & IMMEDIATELY self-terminate pod in finally block.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import shutil
import subprocess
from pathlib import Path

import boto3
import httpx

from caption_vlm import caption_dataset_dir

logging.basicConfig(level=logging.INFO, format="%(asctime)s [LORA-JOB] %(levelname)s %(message)s")
log = logging.getLogger("lora-job")

WORK_DIR = Path("/tmp/lora_job")
DATASET_DIR = WORK_DIR / "dataset"
OUT_DIR = WORK_DIR / "output"
VOLUME_LORAS_DIR = Path("/runpod-volume/loras")


def download_dataset(s3, bucket: str, prefix: str) -> int:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    paginator = s3.get_paginator("list_objects_v2")
    count = 0
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            key = obj["Key"]
            if key.lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                dst = DATASET_DIR / Path(key).name
                s3.download_file(bucket, key, str(dst))
                count += 1
    if count < 5:
        raise ValueError(f"Expected 10-20 training images under {prefix}, found {count}")
    return count


def run_training(character_id: str, max_steps: int, lora_rank: int) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # Шаг A: кэширование латентов и текстовых эмбеддингов Wan 2.2
    subprocess.run(
        [
            "python3", "/opt/trainer/musubi-tuner/wan_cache_latents.py",
            "--dataset_config", "/opt/trainer/dataset_config.toml",
            "--vae", "/runpod-volume/models/vae/Wan2_1_VAE_bf16.safetensors",
        ],
        check=True,
    )
    subprocess.run(
        [
            "python3", "/opt/trainer/musubi-tuner/wan_cache_text_encoder_outputs.py",
            "--dataset_config", "/opt/trainer/dataset_config.toml",
            "--t5", "/runpod-volume/models/text_encoders/umt5-xxl-enc-fp8_e4m3fn.safetensors",
        ],
        check=True,
    )
    # Шаг B: обучение Wan 2.2 LoRA
    subprocess.run(
        [
            "accelerate", "launch", "--num_cpu_threads_per_process", "4",
            "/opt/trainer/musubi-tuner/wan_train_network.py",
            "--task", "i2v-A14B",
            "--dit", "/runpod-volume/models/diffusion_models/Wan2_2-I2V-A14B-HIGH_fp8_e4m3fn_scaled_KJ.safetensors",
            "--dataset_config", "/opt/trainer/dataset_config.toml",
            "--mixed_precision", "bf16",
            "--fp8_base",
            "--optimizer_type", "adamw8bit",
            "--learning_rate", "2e-4",
            "--gradient_checkpointing",
            "--network_module", "networks.lora_wan",
            "--network_dim", str(lora_rank),
            "--network_alpha", str(lora_rank // 2),
            "--max_train_steps", str(max_steps),
            "--sdpa",
            "--blocks_to_swap", "10" if __import__("torch").cuda.get_device_properties(0).total_memory < 28 * 1024**3 else "0",
            "--output_dir", str(OUT_DIR),
            "--output_name", character_id,
        ],
        check=True,
    )
    artifact = OUT_DIR / f"{character_id}.safetensors"
    if not artifact.exists():
        matches = sorted(OUT_DIR.glob("*.safetensors"))
        if not matches:
            raise FileNotFoundError("No .safetensors produced by trainer")
        artifact = matches[-1]
    return artifact


def send_webhook(payload: dict) -> None:
    url = os.environ["WEBHOOK_URL"]
    secret = os.environ["WEBHOOK_SECRET"].encode()
    raw = json.dumps(payload).encode()
    signature = hmac.new(secret, raw, hashlib.sha256).hexdigest()
    resp = httpx.post(
        url,
        content=raw,
        headers={
            "Content-Type": "application/json",
            "X-Webhook-Signature": signature,
        },
        timeout=20.0,
    )
    resp.raise_for_status()


def destroy_self_pod() -> None:
    pod_id = os.environ.get("RUNPOD_POD_ID")
    api_key = os.environ.get("RUNPOD_API_KEY")
    if not pod_id or not api_key:
        return
    httpx.post(
        "https://api.runpod.io/graphql",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "query": "mutation($input: PodTerminateInput!) { podTerminate(input: $input) }",
            "variables": {"input": {"podId": pod_id}},
        },
        timeout=20.0,
    )


def main() -> None:
    if not Path('/runpod-volume/models').exists() and Path('/workspace/models').exists():
        Path('/runpod-volume').symlink_to('/workspace')
    os.environ.setdefault('HF_HOME', '/tmp/hf_cache')
    job_id = os.environ["JOB_ID"]
    character_id = os.environ["CHARACTER_ID"]
    trigger_word = os.getenv("TRIGGER_WORD", "sks_char01")
    max_steps = int(os.getenv("MAX_TRAIN_STEPS", "1200"))
    lora_rank = int(os.getenv("LORA_RANK", "32"))
    bucket = os.getenv("R2_BUCKET", "ai-media-studio-assets")

    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv("R2_ENDPOINT", "https://<account-id>.r2.cloudflarestorage.com"),
        aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
        aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
    )

    try:
        n_imgs = download_dataset(s3, bucket, os.environ["DATASET_R2_PREFIX"])
        log.info("Downloaded %d reference images; starting VLM auto-captioning...", n_imgs)
        caption_dataset_dir(DATASET_DIR, trigger_word=trigger_word)

        log.info("Starting LoRA training (%d steps, rank=%d)...", max_steps, lora_rank)
        safetensors_path = run_training(character_id, max_steps, lora_rank)

        VOLUME_LORAS_DIR.mkdir(parents=True, exist_ok=True)
        final_name = f"{character_id}.safetensors"
        shutil.copyfile(safetensors_path, VOLUME_LORAS_DIR / final_name)

        r2_key = f"loras/{final_name}"
        s3.upload_file(str(safetensors_path), bucket, r2_key)
        log.info("Saved weights to Network Volume and s3://%s/%s", bucket, r2_key)

        send_webhook(
            {
                "job_id": job_id,
                "character_id": character_id,
                "trigger_word": trigger_word,
                "lora_filename": final_name,
                "r2_key": r2_key,
                "status": "ready",
            }
        )
    except Exception as exc:
        log.exception("LoRA job failed: %s", exc)
        send_webhook({"job_id": job_id, "character_id": character_id, "status": "failed", "error": str(exc)})
        raise
    finally:
        log.warning("Executing guaranteed pod self-destruction...")
        destroy_self_pod()


if __name__ == "__main__":
    main()
