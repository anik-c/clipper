"""Layout presets: where the main picture and the facecam go on the 9:16 canvas.

All rects are normalized. A preset only fills in `EditDecision.main` / `.facecam`; the user
can then drag either box, which turns the layout into "custom".
"""

from __future__ import annotations

from .models import Rect, Region

CANVAS_ASPECT = 1080 / 1920
FACE_SHARE = 0.38  # height of the facecam strip in the stacked layouts
# Where a streamer overlay usually sits, used when detection found nothing.
GUESS_FACECAM = Rect(x=0.0, y=0.0, w=0.26, h=0.32)


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _column(src_aspect: float, target_aspect: float, centre_x: float) -> Rect:
    """Full-height (or full-width) slice of the source with pixel aspect `target_aspect`."""
    w = target_aspect / src_aspect
    if w <= 1:
        return Rect(x=_clamp(centre_x - w / 2, 0, 1 - w), y=0, w=w, h=1)
    h = src_aspect / target_aspect
    return Rect(x=0, y=(1 - h) / 2, w=1, h=h)


def facecam_source(face: Rect | None, overlay: Rect | None) -> Rect:
    if overlay is not None:
        return overlay
    if face is not None:  # talking head with no overlay: frame head and shoulders
        cx, cy = face.x + face.w / 2, face.y + face.h / 2
        w, h = min(1.0, face.w * 2.6), min(1.0, face.h * 2.4)
        return Rect(x=_clamp(cx - w / 2, 0, 1 - w), y=_clamp(cy - h * 0.45, 0, 1 - h), w=w, h=h)
    return GUESS_FACECAM


def preset(layout: str, src_aspect: float, face_x: float | None = None,
           face: Rect | None = None, overlay: Rect | None = None) -> tuple[Region, Region | None]:
    """(main, facecam) regions for `layout`. `src_aspect` is source width / height in pixels."""
    centre = face_x if face_x is not None else 0.5
    full = Rect(x=0, y=0, w=1, h=1)

    if layout == "fill":
        return Region(src=_column(src_aspect, CANVAS_ASPECT, centre), dst=full), None

    if layout == "fit":
        h = min(1.0, CANVAS_ASPECT / src_aspect)
        return Region(src=full, dst=Rect(x=0, y=(1 - h) / 2, w=1, h=h)), None

    if layout == "square":
        h = CANVAS_ASPECT  # 1080 px tall box on a 1920 px canvas
        return Region(src=_column(src_aspect, 1.0, centre), dst=Rect(x=0, y=(1 - h) / 2, w=1, h=h)), None

    cam_src = facecam_source(face, overlay)
    # With an overlay the gameplay is everything; keep the centre where the action usually is.
    main_centre = 0.5 if overlay is not None else centre
    if layout in ("facecam_top", "facecam_bottom"):
        cam_h, main_h = FACE_SHARE, 1 - FACE_SHARE
        top = layout == "facecam_top"
        cam_dst = Rect(x=0, y=0 if top else main_h, w=1, h=cam_h)
        main_dst = Rect(x=0, y=cam_h if top else 0, w=1, h=main_h)
        main_src = _column(src_aspect, CANVAS_ASPECT * 1 / main_h, main_centre)
        return (Region(src=main_src, dst=main_dst),
                Region(src=cam_src, dst=cam_dst, border=4, border_color="#000000"))

    if layout == "facecam_pip":
        main = Region(src=_column(src_aspect, CANVAS_ASPECT, main_centre), dst=full)
        cam_dst = Rect(x=0.05, y=0.06, w=0.40, h=0.40 * CANVAS_ASPECT / (4 / 3))  # 4:3 box
        return main, Region(src=cam_src, dst=cam_dst, border=6, border_color="#FFFFFF")

    raise ValueError(f"unknown layout {layout!r}")
