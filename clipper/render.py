"""Cut one clip and reframe it to 1080x1920 with burned-in captions."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from .captions import HEIGHT, WIDTH
from .media import MediaInfo, h264_encoder_args, run


def _even(value: float) -> int:
    return max(2, int(value) // 2 * 2)


def find_face_x(video: Path, start: float, duration: float, info: MediaInfo) -> float | None:
    """Horizontal centre (0..1) of the main face in the clip, or None if there isn't a steady one."""
    import cv2

    w = 640
    h = _even(info.height * w / info.width)
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-ss", f"{start:.2f}", "-t", f"{duration:.2f}",
         "-i", str(video), "-vf", f"fps=1/2,scale={w}:{h}", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
        capture_output=True,
    )
    frames = len(proc.stdout) // (w * h)
    if proc.returncode != 0 or frames == 0:
        return None
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    centres = []
    for i in range(frames):
        frame = np.frombuffer(proc.stdout, dtype=np.uint8, count=w * h, offset=i * w * h).reshape(h, w)
        faces = cascade.detectMultiScale(frame, scaleFactor=1.1, minNeighbors=6, minSize=(48, 48))
        if len(faces):
            x, _, fw, _ = max(faces, key=lambda f: f[2] * f[3])
            centres.append((x + fw / 2) / w)
    if len(centres) < max(2, 0.4 * frames):
        return None
    return float(np.median(centres))


def choose_layout(requested: str, info: MediaInfo, face_x: float | None) -> str:
    if requested != "auto":
        return requested
    if info.width / info.height <= 0.6:  # already vertical
        return "fill"
    # A steady face means a talking-head shot that survives a tight crop; otherwise keep
    # more of the frame (gameplay, screen shares) over a blurred backdrop.
    return "fill" if face_x is not None else "square"


def _video_filter(layout: str, info: MediaInfo, face_x: float | None) -> str:
    sw, sh = info.width, info.height
    if layout == "fill":
        target = WIDTH / HEIGHT
        if sw / sh > target:
            cw, ch = _even(sh * target), sh
            centre = (face_x if face_x is not None else 0.5) * sw
            x, y = int(min(max(centre - cw / 2, 0), sw - cw)), 0
        else:
            cw, ch = sw, _even(sw / target)
            x, y = 0, (sh - ch) // 2
        return f"[0:v]crop={cw}:{ch}:{x}:{y},scale={WIDTH}:{HEIGHT},setsar=1[framed]"

    if layout == "square" and sw > sh:
        centre = (face_x if face_x is not None else 0.5) * sw
        x = int(min(max(centre - sh / 2, 0), sw - sh))
        foreground = f"crop={sh}:{sh}:{x}:0,scale={WIDTH}:{WIDTH}"
    else:  # "fit": the whole frame
        foreground = f"scale={WIDTH}:{HEIGHT}:force_original_aspect_ratio=decrease:force_divisible_by=2"
    # Blur at quarter resolution: far cheaper and it is a blur anyway.
    return (
        "[0:v]split=2[bg0][fg0];"
        f"[bg0]scale={WIDTH // 4}:{HEIGHT // 4}:force_original_aspect_ratio=increase,"
        f"crop={WIDTH // 4}:{HEIGHT // 4},boxblur=10:2,eq=brightness=-0.12,"
        f"scale={WIDTH}:{HEIGHT}[bg];"
        f"[fg0]{foreground},setsar=1[fg];"
        "[bg][fg]overlay=(W-w)/2:(H-h)/2[framed]"
    )


def render_clip(
    video: Path,
    out: Path,
    start: float,
    duration: float,
    info: MediaInfo,
    layout: str,
    face_x: float | None,
    ass_text: str | None,
) -> None:
    """Encode one clip. The subtitle file lives next to the output and ffmpeg runs from
    that directory, which sidesteps filtergraph escaping of arbitrary paths."""
    out.parent.mkdir(parents=True, exist_ok=True)
    graph = _video_filter(layout, info, face_x)
    ass_file = out.with_suffix(".ass")
    if ass_text:
        ass_file.write_text(ass_text, encoding="utf-8")
        graph += f";[framed]ass={ass_file.name}[captioned]"
        last = "captioned"
    else:
        last = "framed"
    if info.fps > 60.5:
        graph += f";[{last}]fps=60[out]"
        last = "out"

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
           "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(Path(video).resolve()),
           "-filter_complex", graph, "-map", f"[{last}]"]
    if info.has_audio:
        cmd += ["-map", "0:a:0", "-af", "loudnorm=I=-14:TP=-1.5:LRA=11",
                "-c:a", "aac", "-b:a", "160k", "-ar", "48000"]
    cmd += [*h264_encoder_args(), "-pix_fmt", "yuv420p", "-movflags", "+faststart", out.name]
    try:
        run(cmd, cwd=out.parent)
    finally:
        ass_file.unlink(missing_ok=True)


def render_thumbnail(clip: Path, out: Path, at: float) -> None:
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{at:.2f}", "-i", str(clip),
         "-frames:v", "1", "-vf", "scale=360:-2", "-q:v", "4", str(out)])
