"""Async Headless ComfyUI REST + WebSocket Client with R2 Upload."""
from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

import boto3
import httpx
import websockets


class ComfyHeadlessClient:
    def __init__(self, base_url: str) -> None:
        self.base_url = base_url.rstrip("/")
        self.ws_url = self.base_url.replace("https://", "wss://").replace("http://", "ws://")
        self.r2 = boto3.client(
            "s3",
            endpoint_url=os.environ.get("R2_ENDPOINT", "https://<account-id>.r2.cloudflarestorage.com"),
            aws_access_key_id=os.environ["R2_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["R2_SECRET_ACCESS_KEY"],
        )

    async def upload_image(self, image_bytes: bytes, filename: str) -> str:
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.post(
                f"{self.base_url}/upload/image",
                files={"image": (filename, image_bytes, "image/png")},
                data={"overwrite": "true"},
            )
            resp.raise_for_status()
            return resp.json()["name"]

    async def run_workflow(
        self,
        workflow: dict[str, Any],
        on_progress: Any | None = None,
    ) -> list[bytes]:
        client_id = str(uuid.uuid4())
        async with httpx.AsyncClient(timeout=60.0) as client:
            res = await client.post(
                f"{self.base_url}/prompt",
                json={"prompt": workflow, "client_id": client_id},
            )
            res.raise_for_status()
            prompt_id = res.json()["prompt_id"]

        async with websockets.connect(
            f"{self.ws_url}/ws?clientId={client_id}",
            max_size=16 * 1024 * 1024,
        ) as ws:
            async for raw in ws:
                if isinstance(raw, bytes):
                    continue
                msg = json.loads(raw)
                msg_type = msg.get("type")
                data = msg.get("data", {})
                if msg_type == "progress" and on_progress:
                    await on_progress(data["value"], data["max"])
                elif msg_type == "executing" and data.get("node") is None and data.get("prompt_id") == prompt_id:
                    break
                elif msg_type == "execution_error" and data.get("prompt_id") == prompt_id:
                    raise RuntimeError(f"ComfyUI execution error: {data}")

        return await self._download_outputs(prompt_id)

    async def _download_outputs(self, prompt_id: str) -> list[bytes]:
        files: list[bytes] = []
        async with httpx.AsyncClient(timeout=120.0) as client:
            hist = (await client.get(f"{self.base_url}/history/{prompt_id}")).json()
            outputs = hist[prompt_id]["outputs"]
            for node_out in outputs.values():
                for media in node_out.get("gifs", []) + node_out.get("images", []):
                    params = {
                        "filename": media["filename"],
                        "subfolder": media.get("subfolder", ""),
                        "type": media.get("type", "output"),
                    }
                    r = await client.get(f"{self.base_url}/view", params=params)
                    r.raise_for_status()
                    files.append(r.content)
        return files

    def upload_result_to_r2(self, data: bytes, key: str, content_type: str = "video/mp4") -> str:
        bucket = os.getenv("R2_BUCKET", "ai-media-studio-assets")
        self.r2.put_object(Bucket=bucket, Key=key, Body=data, ContentType=content_type)
        return f"s3://{bucket}/{key}"
