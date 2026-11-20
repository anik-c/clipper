"""Small, seek-friendly copies of each clip's neighbourhood for the browser editor.

The editor never streams the original (often a multi-GB file on a slow disk). Each proxy
covers the clip plus PAD seconds either side so the user can extend the trim.
"""

from __future__ import annotations

from pathlib import Path

from .media import MediaInfo, listed_encoders, run

PAD = 30.0
HEIGHT = 540


def window(start: float, end: float, info: MediaInfo) -> tuple[float, float]:
    return max(0.0, start - PAD), min(info.duration, end + PAD)


def make(video: Path, out: Path, start: float, end: float, info: MediaInfo) -> None:
    tmp = out.with_name(out.stem + ".part.mp4")
    # Software encoders only for proxies: tiny frames, and no GPU upload needed.
    args = (["-c:v", "libx264", "-preset", "veryfast", "-crf", "28"] if " libx264 " in listed_encoders()
            else ["-c:v", "libopenh264", "-b:v", "1500k"])
    height = min(HEIGHT, info.height // 2 * 2) or HEIGHT
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(video),
           "-vf", f"scale=-2:{height},fps=30", *args, "-g", "15", "-pix_fmt", "yuv420p"]
    if info.has_audio:
        cmd += ["-c:a", "aac", "-b:a", "96k", "-ac", "2"]
    cmd += ["-movflags", "+faststart", str(tmp)]
    try:
        run(cmd)
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
