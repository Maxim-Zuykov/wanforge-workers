"""Production RunPod GraphQL orchestrator for Session Pod & One-off LoRA Jobs."""
from __future__ import annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Any

import httpx

RUNPOD_GQL_URL = "https://api.runpod.io/graphql"


@dataclass(frozen=True)
class PodRuntime:
    pod_id: str
    comfy_base_url: str
    gpu_type: str


class RunPodOrchestrator:
    def __init__(
        self,
        api_key: str | None = None,
        network_volume_id: str = "vol_wan22_prod_01",
        comfy_image: str = "ghcr.io/your-org/wan22-comfyui:latest",
        trainer_image: str = "ghcr.io/your-org/musubi-lora-trainer:latest",
    ) -> None:
        self.api_key = api_key or os.environ["RUNPOD_API_KEY"]
        self.network_volume_id = network_volume_id
        self.comfy_image = comfy_image
        self.trainer_image = trainer_image
        self._headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

    async def _gql(self, query: str, variables: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                RUNPOD_GQL_URL,
                headers=self._headers,
                json={"query": query, "variables": variables},
            )
            resp.raise_for_status()
            payload = resp.json()
            if "errors" in payload:
                raise RuntimeError(f"RunPod GraphQL error: {payload['errors']}")
            return payload["data"]

    async def start_session_pod(self, user_id: str) -> PodRuntime:
        """Provisions an on-demand GPU pod with Network Volume and Watchdog."""
        mutation = """
        mutation DeploySessionPod($input: PodFindAndDeployOnDemandInput!) {
          podFindAndDeployOnDemand(input: $input) {
            id
            desiredStatus
            machine { gpuDisplayName }
          }
        }
        """
        variables = {
            "input": {
                "cloudType": "SECURE",
                "gpuCount": 1,
                "volumeInGb": 0,
                "containerDiskInGb": 30,
                "minVcpuCount": 8,
                "minMemoryInGb": 48,
                "gpuTypeId": "NVIDIA GeForce RTX 5090",
                "name": f"wan22-session-{user_id}",
                "imageName": self.comfy_image,
                "networkVolumeId": self.network_volume_id,
                "volumeMountPath": "/runpod-volume",
                "ports": "8188/http",
                "env": [
                    {"key": "RUNPOD_API_KEY", "value": self.api_key},
                    {"key": "COMFY_PORT", "value": "8188"},
                    {"key": "COMFY_IDLE_TIMEOUT_SEC", "value": "600"},
                    {"key": "R2_BUCKET", "value": "ai-media-studio-assets"},
                    {"key": "R2_ENDPOINT", "value": "https://<account-id>.r2.cloudflarestorage.com"},
                    {"key": "R2_ACCESS_KEY_ID", "value": os.environ["R2_ACCESS_KEY_ID"]},
                    {"key": "R2_SECRET_ACCESS_KEY", "value": os.environ["R2_SECRET_ACCESS_KEY"]},
                ],
            }
        }
        data = await self._gql(mutation, variables)
        pod_id = data["podFindAndDeployOnDemand"]["id"]
        comfy_url = f"https://{pod_id}-8188.proxy.runpod.net"
        await self.wait_until_comfy_ready(comfy_url)
        return PodRuntime(
            pod_id=pod_id,
            comfy_base_url=comfy_url,
            gpu_type="NVIDIA GeForce RTX 5090",
        )

    async def launch_lora_training_job(
        self,
        job_id: str,
        character_id: str,
        dataset_r2_prefix: str,
        trigger_word: str = "sks_char01",
        max_train_steps: int = 1200,
    ) -> str:
        """Spawns an isolated one-off pod that self-terminates after webhook."""
        mutation = """
        mutation DeployLoraJob($input: PodFindAndDeployOnDemandInput!) {
          podFindAndDeployOnDemand(input: $input) { id }
        }
        """
        variables = {
            "input": {
                "cloudType": "SECURE",
                "gpuCount": 1,
                "volumeInGb": 0,
                "containerDiskInGb": 40,
                "gpuTypeId": "NVIDIA GeForce RTX 5090",
                "name": f"lora-job-{job_id}",
                "imageName": self.trainer_image,
                "networkVolumeId": self.network_volume_id,
                "volumeMountPath": "/runpod-volume",
                "env": [
                    {"key": "RUNPOD_API_KEY", "value": self.api_key},
                    {"key": "JOB_ID", "value": job_id},
                    {"key": "CHARACTER_ID", "value": character_id},
                    {"key": "DATASET_R2_PREFIX", "value": dataset_r2_prefix},
                    {"key": "TRIGGER_WORD", "value": trigger_word},
                    {"key": "MAX_TRAIN_STEPS", "value": str(max_train_steps)},
                    {"key": "LORA_RANK", "value": "32"},
                    {"key": "R2_BUCKET", "value": "ai-media-studio-assets"},
                    {"key": "R2_ENDPOINT", "value": "https://<account-id>.r2.cloudflarestorage.com"},
                    {"key": "R2_ACCESS_KEY_ID", "value": os.environ["R2_ACCESS_KEY_ID"]},
                    {"key": "R2_SECRET_ACCESS_KEY", "value": os.environ["R2_SECRET_ACCESS_KEY"]},
                    {"key": "WEBHOOK_URL", "value": "https://api.your-domain.com/webhooks/lora-ready"},
                    {"key": "WEBHOOK_SECRET", "value": os.environ["WEBHOOK_SECRET"]},
                ],
            }
        }
        data = await self._gql(mutation, variables)
        return data["podFindAndDeployOnDemand"]["id"]

    async def terminate_pod(self, pod_id: str) -> None:
        mutation = """
        mutation TerminatePod($input: PodTerminateInput!) {
          podTerminate(input: $input)
        }
        """
        await self._gql(mutation, {"input": {"podId": pod_id}})

    async def wait_until_comfy_ready(
        self, comfy_url: str, timeout_sec: int = 240
    ) -> None:
        deadline = asyncio.get_running_loop().time() + timeout_sec
        async with httpx.AsyncClient(timeout=5.0) as client:
            while asyncio.get_running_loop().time() < deadline:
                try:
                    r = await client.get(f"{comfy_url}/system_stats")
                    if r.status_code == 200:
                        return
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(4.0)
        raise TimeoutError(f"ComfyUI at {comfy_url} did not become healthy in {timeout_sec}s")
