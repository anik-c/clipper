"""Find the streamer's face across the whole video.

Streams usually show the streamer in a small fixed overlay (a "facecam") over gameplay;
podcasts and vlogs are a big talking head. Sampling frames across the whole recording and
looking for a face that stays in one place separates the two.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .media import MediaInfo
from .models import Rect

SAMPLES = 24
WIDTH = 640


@dataclass
class FaceInfo:
    face: Rect | None = None      # median box of the steady face, normalized
    overlay: Rect | None = None   # the facecam overlay box when the face is a small inset
    hits: float = 0.0             # share of sampled frames where that face was found

    def to_dict(self) -> dict:
        return {"face": self.face.model_dump() if self.face else None,
                "overlay": self.overlay.model_dump() if self.overlay else None, "hits": self.hits}

    @classmethod
    def from_dict(cls, d: dict) -> "FaceInfo":
        return cls(Rect(**d["face"]) if d.get("face") else None,
                   Rect(**d["overlay"]) if d.get("overlay") else None, d.get("hits", 0.0))


def _frame(video: Path, at: float, w: int, h: int) -> np.ndarray | None:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-noaccurate_seek", "-ss", f"{at:.2f}", "-i", str(video),
         "-frames:v", "1", "-vf", f"scale={w}:{h}", "-pix_fmt", "gray", "-f", "rawvideo", "-"],
        capture_output=True,
    )
    if proc.returncode != 0 or len(proc.stdout) < w * h:
        return None
    return np.frombuffer(proc.stdout, dtype=np.uint8, count=w * h).reshape(h, w)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def overlay_from_face(face: Rect) -> Rect | None:
    """A small face near an edge is a facecam overlay; estimate the overlay box around it."""
    if face.w > 0.16:
        return None  # big face: talking head, not an inset
    cx, cy = face.x + face.w / 2, face.y + face.h / 2
    near_edge = min(cx, 1 - cx) < 0.3 or min(cy, 1 - cy) < 0.25
    if not near_edge:
        return None
    w, h = min(0.5, face.w * 3.2), min(0.6, face.h * 3.2)
    return Rect(x=_clamp(cx - w / 2, 0, 1 - w), y=_clamp(cy - h * 0.45, 0, 1 - h), w=w, h=h)


def detect(video: Path, info: MediaInfo) -> FaceInfo:
    import cv2

    h = max(2, int(info.height * WIDTH / info.width) // 2 * 2)
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    span = info.duration
    times = [span * (i + 0.5) / SAMPLES for i in range(SAMPLES)]
    boxes, sampled = [], 0
    for t in times:
        frame = _frame(video, t, WIDTH, h)
        if frame is None:
            continue
        sampled += 1
        faces = cascade.detectMultiScale(frame, scaleFactor=1.1, minNeighbors=6, minSize=(24, 24))
        for x, y, fw, fh in faces:
            boxes.append((x / WIDTH, y / h, fw / WIDTH, fh / h))
    if not sampled or not boxes:
        return FaceInfo()

    arr = np.array(boxes)
    centres = arr[:, :2] + arr[:, 2:] / 2
    # The steady face is the box whose neighbourhood holds the most detections.
    near = np.linalg.norm(centres[:, None] - centres[None], axis=2) < 0.06
    best = int(np.argmax(near.sum(axis=1)))
    members = arr[near[best]]
    hits = len(members) / sampled
    if hits < 0.35:
        return FaceInfo(hits=round(hits, 2))
    x, y, w, hh = np.median(members, axis=0)
    face = Rect(x=float(x), y=float(y), w=float(w), h=float(hh))
    return FaceInfo(face, overlay_from_face(face), round(hits, 2))
