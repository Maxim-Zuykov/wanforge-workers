"""Headless ComfyUI Idle Watchdog daemon.
Polls /queue every 15s and self-terminates the cloud GPU pod after 10m idle.
"""
from __future__ import annotations

import logging
import os
import signal
import sys
import time
from pathlib import Path

import httpx

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [WATCHDOG] %(levelname)s %(message)s",
)
log = logging.getLogger("watchdog")

COMFY_URL = f"http://127.0.0.1:{os.getenv('COMFY_PORT', '8188')}"
IDLE_TIMEOUT_SEC = int(os.getenv("COMFY_IDLE_TIMEOUT_SEC", "600"))
POLL_INTERVAL_SEC = 15
BUSY_LOCK_FILE = Path("/tmp/pipeline_busy.lock")  # Created during VLM / FFmpeg steps


def is_comfy_busy() -> bool:
    if BUSY_LOCK_FILE.exists():
        return True
    try:
        resp = httpx.get(f"{COMFY_URL}/queue", timeout=4.0)
        resp.raise_for_status()
        data = resp.json()
        running = len(data.get("queue_running", []))
        pending = len(data.get("queue_pending", []))
        return (running + pending) > 0
    except httpx.HTTPError as exc:
        # While ComfyUI is still booting or restarting, treat as busy to avoid premature kill
        log.warning("ComfyUI /queue unreachable (%s); holding idle timer", exc)
        return True


def terminate_self() -> None:
    pod_id = os.environ.get("RUNPOD_POD_ID")
    api_key = os.environ.get("RUNPOD_API_KEY")
    if not pod_id or not api_key:
        log.error("Missing RUNPOD_POD_ID or RUNPOD_API_KEY — cannot self-terminate")
        sys.exit(1)

    log.warning("Idle limit (%ss) reached. Terminating RunPod pod %s...", IDLE_TIMEOUT_SEC, pod_id)
    resp = httpx.post(
        "https://api.runpod.io/graphql",
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "query": "mutation($input: PodTerminateInput!) { podTerminate(input: $input) }",
            "variables": {"input": {"podId": pod_id}},
        },
        timeout=20.0,
    )
    resp.raise_for_status()
    log.info("RunPod podTerminate acknowledged: %s", resp.text)


def main() -> None:
    stop_requested = False

    def _handle_sig(_signum: int, _frame: object) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    idle_since: float | None = None
    log.info("Started Watchdog: timeout=%ss, poll=%ss", IDLE_TIMEOUT_SEC, POLL_INTERVAL_SEC)

    while not stop_requested:
        if is_comfy_busy():
            if idle_since is not None:
                log.info("Work detected on /queue — resetting idle counter")
            idle_since = None
        else:
            now = time.monotonic()
            if idle_since is None:
                idle_since = now
                log.info("Queue drained — starting idle countdown (%ss)", IDLE_TIMEOUT_SEC)
            else:
                elapsed = now - idle_since
                if elapsed >= IDLE_TIMEOUT_SEC:
                    terminate_self()
                    return
                if int(elapsed) % 60 < POLL_INTERVAL_SEC:
                    log.info("Idle %.0fs / %ss", elapsed, IDLE_TIMEOUT_SEC)
        time.sleep(POLL_INTERVAL_SEC)


if __name__ == "__main__":
    main()
