"""FastAPI Control Plane + VPS Management API (Bearer Auth, /api/logs, /api/deploy/hot-update)."""
from __future__ import annotations

import base64
import hashlib
import hmac
import io
import os
import secrets
import subprocess
import tarfile
import time
import uuid
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

from orchestrator.runpod_manager import RunPodOrchestrator as CloudOrchestrator

app = FastAPI(title="WanForge Pipeline Gateway", version="1.1.0")
orchestrator = CloudOrchestrator()

APP_DIR = Path(os.getenv("WANFORGE_APP_DIR", "/opt/wanforge")).resolve()
ADMIN_USER = os.getenv("ADMIN_USER", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")
TOKEN_SECRET = (os.getenv("ADMIN_TOKEN_SECRET") or secrets.token_hex(32)).encode()
TOKEN_TTL_SEC = 12 * 3600
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET", "").encode()
MAX_HOT_UPDATE_BYTES = 10 * 1024 * 1024  # 10 MB

# Replace with Redis hash in multi-user SaaS mode
ACTIVE_SESSIONS: dict[str, dict[str, str]] = {}


def _issue_bearer_token(username: str) -> str:
    exp = int(time.time()) + TOKEN_TTL_SEC
    payload = f"{username}:{exp}".encode()
    sig = hmac.new(TOKEN_SECRET, payload, hashlib.sha256).hexdigest()
    return base64.urlsafe_b64encode(f"{username}:{exp}:{sig}".encode()).decode()


def require_admin(authorization: str = Header(..., alias="Authorization")) -> str:
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Missing Bearer token")
    raw_token = authorization.removeprefix("Bearer ").strip()
    try:
        decoded = base64.urlsafe_b64decode(raw_token.encode()).decode()
        username, exp_str, sig = decoded.split(":", 2)
        exp = int(exp_str)
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Malformed token") from exc

    if time.time() > exp:
        raise HTTPException(status_code=401, detail="Token expired")

    expected = hmac.new(TOKEN_SECRET, f"{username}:{exp}".encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, sig):
        raise HTTPException(status_code=401, detail="Invalid token signature")
    return username


class LoginRequest(BaseModel):
    username: str
    password: str


class HotUpdateRequest(BaseModel):
    archive_base64: str = Field(..., min_length=16)
    restart_service: bool = True


class VideoJobRequest(BaseModel):
    user_id: str
    reference_image_url: str
    prompt: str = Field(..., min_length=3, max_length=1500)
    character_lora: str | None = "sks_char01.safetensors"
    duration_sec: int = Field(default=15, ge=5, le=30)
    use_vlm_extend: bool = True


class LoraTrainRequest(BaseModel):
    user_id: str
    character_id: str
    dataset_r2_prefix: str
    trigger_word: str = "sks_char01"
    steps: int = Field(default=1200, ge=600, le=2500)


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "service": "wanforge"}


@app.post("/api/auth/login")
async def login(req: LoginRequest) -> dict[str, str | int]:
    if not ADMIN_PASSWORD:
        raise HTTPException(status_code=503, detail="ADMIN_PASSWORD is not configured in .env")
    user_ok = hmac.compare_digest(req.username, ADMIN_USER)
    pass_ok = hmac.compare_digest(req.password, ADMIN_PASSWORD)
    if not (user_ok and pass_ok):
        raise HTTPException(status_code=401, detail="Invalid credentials")
    return {"access_token": _issue_bearer_token(req.username), "expires_in": TOKEN_TTL_SEC}


@app.get("/api/status")
async def api_status(_admin: str = Depends(require_admin)) -> dict[str, object]:
    return {
        "provider": "runpod",
        "mode": "mvp_session",
        "active_sessions": ACTIVE_SESSIONS,
        "app_dir": str(APP_DIR),
    }


@app.get("/api/logs")
async def api_logs(
    lines: int = Query(default=100, ge=10, le=500),
    _admin: str = Depends(require_admin),
) -> dict[str, str]:
    proc = subprocess.run(
        ["journalctl", "-u", "wanforge.service", "-n", str(lines), "--no-pager"],
        capture_output=True,
        text=True,
        timeout=10,
    )
    return {"logs": proc.stdout or proc.stderr}


@app.post("/api/deploy/hot-update")
async def hot_update(
    req: HotUpdateRequest,
    bg: BackgroundTasks,
    _admin: str = Depends(require_admin),
) -> dict[str, object]:
    try:
        raw_archive = base64.b64decode(req.archive_base64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 archive") from exc

    if len(raw_archive) > MAX_HOT_UPDATE_BYTES:
        raise HTTPException(status_code=413, detail="Archive exceeds 10 MB limit")

    extracted_files: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(raw_archive), mode="r:gz") as tar:
        members = tar.getmembers()
        for member in members:
            if member.issym() or member.islnk() or not (member.isfile() or member.isdir()):
                raise HTTPException(status_code=400, detail=f"Unsafe archive entry: {member.name}")
            target_path = (APP_DIR / member.name).resolve()
            if not target_path.is_relative_to(APP_DIR):
                raise HTTPException(status_code=400, detail=f"Path traversal blocked: {member.name}")
            if target_path.name == ".env":
                raise HTTPException(status_code=400, detail="Overwriting .env via hot-update is forbidden")

        for member in members:
            target_path = (APP_DIR / member.name).resolve()
            if member.isdir():
                target_path.mkdir(parents=True, exist_ok=True)
            else:
                target_path.parent.mkdir(parents=True, exist_ok=True)
                src = tar.extractfile(member)
                if src is not None:
                    target_path.write_bytes(src.read())
                    extracted_files.append(member.name)

    if req.restart_service:
        def _restart() -> None:
            time.sleep(0.5)
            subprocess.Popen(["systemctl", "restart", "wanforge.service"])

        bg.add_task(_restart)

    return {"status": "updated", "files": extracted_files, "restarting": req.restart_service}


@app.post("/sessions/start")
async def start_session(
    user_id: str, _admin: str = Depends(require_admin)
) -> dict[str, str]:
    if user_id in ACTIVE_SESSIONS:
        return {"status": "already_hot", **ACTIVE_SESSIONS[user_id]}
    runtime = await orchestrator.start_session_pod(user_id=user_id)
    pod_ref = str(getattr(runtime, "pod_id", getattr(runtime, "instance_id", "")))
    ACTIVE_SESSIONS[user_id] = {
        "pod_id": pod_ref,
        "comfy_url": runtime.comfy_base_url,
    }
    return {"status": "ready", **ACTIVE_SESSIONS[user_id]}


@app.post("/sessions/stop")
async def stop_session(
    user_id: str, _admin: str = Depends(require_admin)
) -> dict[str, str]:
    session = ACTIVE_SESSIONS.pop(user_id, None)
    if not session:
        raise HTTPException(status_code=404, detail="No active GPU session for user")
    await orchestrator.terminate_pod(session["pod_id"])
    return {"status": "terminated", "pod_id": session["pod_id"]}


@app.post("/jobs/video")
async def enqueue_video(
    req: VideoJobRequest, _admin: str = Depends(require_admin)
) -> dict[str, str]:
    session = ACTIVE_SESSIONS.get(req.user_id)
    if not session:
        raise HTTPException(status_code=409, detail="GPU Pod offline. Call /sessions/start first.")
    job_id = str(uuid.uuid4())
    return {
        "job_id": job_id,
        "status": "queued",
        "comfy_url": session["comfy_url"],
        "strategy": "context_window",
    }


@app.post("/jobs/train-lora")
async def trigger_lora_training(
    req: LoraTrainRequest, _admin: str = Depends(require_admin)
) -> dict[str, str]:
    job_id = f"lora-{uuid.uuid4().hex[:8]}"
    pod_id = await orchestrator.launch_lora_training_job(
        job_id=job_id,
        character_id=req.character_id,
        dataset_r2_prefix=req.dataset_r2_prefix,
        trigger_word=req.trigger_word,
        max_train_steps=req.steps,
    )
    return {"job_id": job_id, "worker_pod_id": pod_id, "status": "provisioning"}


@app.post("/webhooks/lora-ready")
async def lora_ready_webhook(
    request: Request,
    x_signature: str = Header(..., alias="X-Webhook-Signature"),
) -> dict[str, Literal["ok"]]:
    if not WEBHOOK_SECRET:
        raise HTTPException(status_code=503, detail="WEBHOOK_SECRET is not configured")
    raw_body = await request.body()
    expected = hmac.new(WEBHOOK_SECRET, raw_body, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, x_signature):
        raise HTTPException(status_code=401, detail="Invalid HMAC signature")
    payload = await request.json()
    print(f"[WEBHOOK] LoRA ready: {payload['character_id']} -> {payload['lora_filename']}")
    return {"status": "ok"}
