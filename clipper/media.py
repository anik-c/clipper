"""Thin wrappers around ffmpeg / ffprobe."""

from __future__ import annotations

import functools
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path

SAMPLE_RATE = 16000


class MediaError(RuntimeError):
    pass


@dataclass
class MediaInfo:
    duration: float
    width: int
    height: int
    fps: float
    has_video: bool
    has_audio: bool


def run(cmd: list[str], cwd: Path | None = None) -> subprocess.CompletedProcess:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True)
    if proc.returncode != 0:
        tail = proc.stderr.decode(errors="replace").strip().splitlines()[-8:]
        raise MediaError(f"{cmd[0]} failed:\n" + "\n".join(tail))
    return proc


def _fraction(text: str) -> float:
    try:
        num, _, den = text.partition("/")
        return float(num) / float(den or 1)
    except (ValueError, ZeroDivisionError):
        return 0.0


def probe(path: Path) -> MediaInfo:
    if not Path(path).is_file():
        raise MediaError(f"File not found: {path}")
    out = run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    ).stdout
    data = json.loads(out)
    video = next((s for s in data.get("streams", []) if s.get("codec_type") == "video"
                  and not s.get("disposition", {}).get("attached_pic")), None)
    audio = next((s for s in data.get("streams", []) if s.get("codec_type") == "audio"), None)
    duration = float(data.get("format", {}).get("duration") or 0)
    if duration <= 0:
        raise MediaError(f"Could not read a duration from {path}")

    width = height = 0
    fps = 0.0
    if video:
        width, height = int(video["width"]), int(video["height"])
        rotation = 0
        for side in video.get("side_data_list", []):
            rotation = int(side.get("rotation", 0) or 0)
        if abs(rotation) in (90, 270):  # ffmpeg auto-rotates on decode
            width, height = height, width
        fps = _fraction(video.get("avg_frame_rate", "0")) or _fraction(video.get("r_frame_rate", "0"))
    return MediaInfo(duration, width, height, fps, video is not None, audio is not None)


def extract_pcm(video: Path, out: Path) -> None:
    """Decode the audio track to raw 16 kHz mono signed 16-bit PCM."""
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(video), "-vn",
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", str(out)])


@functools.lru_cache(maxsize=1)
def h264_encoder_args() -> tuple[str, ...]:
    """Pick the best H.264 encoder this ffmpeg build has (distro builds often lack libx264)."""
    encoders = run(["ffmpeg", "-hide_banner", "-encoders"]).stdout.decode()
    if " libx264 " in encoders:
        return ("-c:v", "libx264", "-preset", "veryfast", "-crf", "20")
    if " libopenh264 " in encoders:
        return ("-c:v", "libopenh264", "-profile:v", "high", "-b:v", "8M", "-maxrate", "10M")
    raise MediaError("This ffmpeg build has no software H.264 encoder (need libx264 or libopenh264).")
