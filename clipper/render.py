"""Render one edited clip to a 1080x1920 MP4 with burned-in captions."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable

import numpy as np

from . import captions, filtergraph, media
from .facecam import FaceInfo
from .media import MediaInfo, run
from .models import EditDecision, Word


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


def default_layout(requested: str, info: MediaInfo, face_x: float | None, faces: FaceInfo,
                   content_type: str) -> str:
    if requested != "auto":
        return requested
    if info.width / info.height <= 0.6:  # already vertical
        return "fill"
    if faces.overlay is not None and content_type in ("gaming", "stream"):
        return "facecam_top"  # streamer overlay over gameplay: face on top, game below
    # A steady face means a talking-head shot that survives a tight crop; otherwise keep
    # more of the frame (gameplay, screen shares) over a blurred backdrop.
    return "fill" if face_x is not None else "square"


def render_edit(
    video: Path,
    out: Path,
    ed: EditDecision,
    info: MediaInfo,
    words: list[Word],
    progress: Callable[[float], None] = lambda f: None,
) -> None:
    """Encode one clip. The subtitle file lives next to the output and ffmpeg runs from
    that directory, which sidesteps filtergraph escaping of arbitrary paths."""
    out.parent.mkdir(parents=True, exist_ok=True)
    ass_file = out.with_suffix(".ass")
    tmp = out.with_name(out.stem + ".part.mp4")
    ass_text = None
    if ed.captions.enabled or (ed.title.enabled and ed.title.text.strip()):
        ass_text = captions.build_ass(words, ed.duration, ed.captions, ed.title)
        ass_file.write_text(ass_text, encoding="utf-8")
    enc = media.encoder()
    graph = filtergraph.build(ed, info.width, info.height, info.fps, info.has_audio,
                              ass_file.name if ass_text else None)
    fg, video_label = graph.filter, graph.video_label
    if enc.upload:
        fg += f";[{video_label}]format=nv12,{enc.upload}[hw]"
        video_label = "hw"

    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *enc.pre_input,
           "-ss", f"{ed.start:.3f}", "-t", f"{ed.end - ed.start + 0.5:.3f}", "-i", str(Path(video).resolve()),
           "-filter_complex", fg, "-map", f"[{video_label}]"]
    if graph.audio_label:
        cmd += ["-map", f"[{graph.audio_label}]", "-c:a", "aac", "-b:a", "192k"]
    if not enc.upload:
        cmd += ["-pix_fmt", "yuv420p"]
    cmd += [*enc.args, "-movflags", "+faststart", tmp.name]
    try:
        media.run_with_progress(cmd, graph.duration, progress, cwd=out.parent)
        tmp.replace(out)
    finally:
        ass_file.unlink(missing_ok=True)
        tmp.unlink(missing_ok=True)


def render_thumbnail(clip: Path, out: Path, at: float) -> None:
    run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{at:.2f}", "-i", str(clip),
         "-frames:v", "1", "-vf", "scale=360:-2", "-q:v", "4", str(out)])
