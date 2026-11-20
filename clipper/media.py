"""Thin wrappers around ffmpeg / ffprobe."""

from __future__ import annotations

import functools
import json
import os
import subprocess
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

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


@dataclass(frozen=True)
class Encoder:
    name: str
    pre_input: tuple[str, ...] = ()   # e.g. the VAAPI device
    upload: str = ""                  # filter appended to the graph to hand frames to the GPU
    args: tuple[str, ...] = ()


# Best first. GPU encoders are tried with a real encode: being listed by `ffmpeg -encoders`
# does not mean the driver supports H.264 (Fedora's mesa VAAPI, for one, does not).
_RENDER_NODE = "/dev/dri/renderD128"
CANDIDATES = {
    "h264_nvenc": Encoder("h264_nvenc", args=("-c:v", "h264_nvenc", "-preset", "p5", "-cq", "21", "-b:v", "0")),
    "h264_vaapi": Encoder("h264_vaapi", ("-vaapi_device", _RENDER_NODE), "format=nv12,hwupload",
                          ("-c:v", "h264_vaapi", "-qp", "21")),
    "h264_qsv": Encoder("h264_qsv", args=("-c:v", "h264_qsv", "-global_quality", "21", "-look_ahead", "0")),
    "libx264": Encoder("libx264", args=("-c:v", "libx264", "-preset", "medium", "-crf", "19")),
    "libopenh264": Encoder("libopenh264", args=("-c:v", "libopenh264", "-profile:v", "high",
                                                "-b:v", "9M", "-maxrate", "12M")),
}


def _works(enc: Encoder) -> bool:
    vf = "format=yuv420p" + (f",{enc.upload}" if enc.upload else "")
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-loglevel", "error", *enc.pre_input, "-f", "lavfi",
             "-i", "testsrc2=s=1080x1920:r=30:d=0.3", "-vf", vf, *enc.args, "-f", "null", "-"],
            capture_output=True, timeout=30,
        )
    except (subprocess.TimeoutExpired, OSError):
        return False
    return proc.returncode == 0


@functools.lru_cache(maxsize=1)
def encoder() -> Encoder:
    """The fastest H.264 encoder that actually works here. CLIPPER_ENCODER forces one."""
    listed = listed_encoders()
    forced = os.environ.get("CLIPPER_ENCODER")
    names = [forced] if forced else list(CANDIDATES)
    for name in names:
        enc = CANDIDATES.get(name)
        if enc and f" {name} " in listed and _works(enc):
            return enc
    raise MediaError("No working H.264 encoder found (need libx264, libopenh264 or a GPU encoder)"
                     + (f"; CLIPPER_ENCODER={forced} did not work." if forced else "."))


@functools.lru_cache(maxsize=1)
def listed_encoders() -> str:
    return run(["ffmpeg", "-hide_banner", "-encoders"]).stdout.decode()


def run_with_progress(cmd: list[str], total: float, progress: Callable[[float], None],
                      cwd: Path | None = None) -> None:
    """Run ffmpeg, reporting 0..1 from its `-progress` output."""
    cmd = [cmd[0], "-progress", "pipe:1", "-nostats", *cmd[1:]]
    proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    err_lines: list[str] = []
    reader = threading.Thread(target=lambda: err_lines.extend(proc.stderr), daemon=True)
    reader.start()
    for line in proc.stdout:
        if line.startswith("out_time_us=") and total > 0:
            try:
                progress(min(1.0, int(line.split("=", 1)[1]) / 1e6 / total))
            except ValueError:
                pass
    proc.wait()
    reader.join(timeout=5)
    if proc.returncode != 0:
        tail = "".join(err_lines).strip().splitlines()[-8:]
        raise MediaError(f"{cmd[0]} failed:\n" + "\n".join(tail))
