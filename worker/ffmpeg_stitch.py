"""Multi-Shot 15-30s Video Continuity & FFmpeg Stitcher."""
from __future__ import annotations

import subprocess
from pathlib import Path


def extract_last_frame(clip_path: Path, out_frame_path: Path) -> Path:
    """Извлекает последний кадр шота N для I2V-инициализации шота N+1 без скачка позы."""
    cmd = [
        "ffmpeg", "-y",
        "-sseof", "-0.08",
        "-i", str(clip_path),
        "-update", "1",
        "-q:v", "1",
        str(out_frame_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return out_frame_path


def stitch_shots_xfade(
    clips: list[Path],
    output_path: Path,
    fade_duration: float = 0.25,
    clip_duration: float = 5.0,
) -> Path:
    """Склеивает пачку 5-секундных шотов Wan 2.2 в единый 15-30с MP4 (yuv420p для Telegram/Web)."""
    if len(clips) == 1:
        output_path.write_bytes(clips[0].read_bytes())
        return output_path

    inputs: list[str] = []
    for clip in clips:
        inputs.extend(["-i", str(clip)])

    filters: list[str] = []
    prev_label = "[0:v]"
    for idx in range(1, len(clips)):
        offset = round(idx * (clip_duration - fade_duration), 3)
        out_label = f"[v{idx}]" if idx < len(clips) - 1 else "[vout]"
        filters.append(
            f"{prev_label}[{idx}:v]xfade=transition=fade:duration={fade_duration}:offset={offset}{out_label}"
        )
        prev_label = out_label

    cmd = [
        "ffmpeg", "-y",
        *inputs,
        "-filter_complex", ";".join(filters),
        "-map", "[vout]",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(output_path),
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    return output_path
