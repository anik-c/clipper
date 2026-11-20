"""EditDecision -> ffmpeg filtergraph. Pure functions, no I/O, so they are easy to test.

The input is opened with `-ss <edit start>`, so every time here is relative to the clip start.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import EditDecision, Rect, Region, kept_ranges

WIDTH, HEIGHT = 1080, 1920
JOIN_FADE = 0.03  # seconds of audio fade at each cut, so joins do not click


def _even(v: float) -> int:
    return max(2, int(round(v)) // 2 * 2)


def crop_box(src: Rect, dst: Rect, sw: int, sh: int, cw: int = WIDTH, ch: int = HEIGHT) -> tuple[int, int, int, int]:
    """Source pixel crop (w, h, x, y): `src` shrunk around its centre to the shape of `dst`
    so scaling it into `dst` never distorts. The editor preview uses the same maths."""
    w, h = src.w * sw, src.h * sh
    target = (dst.w * cw) / (dst.h * ch)
    if w / h > target:
        w = h * target
    else:
        h = w / target
    cx, cy = (src.x + src.w / 2) * sw, (src.y + src.h / 2) * sh
    w, h = min(_even(w), sw // 2 * 2), min(_even(h), sh // 2 * 2)
    x = int(min(max(cx - w / 2, 0), sw - w))
    y = int(min(max(cy - h / 2, 0), sh - h))
    return w, h, x, y


def dst_box(dst: Rect, cw: int = WIDTH, ch: int = HEIGHT) -> tuple[int, int, int, int]:
    return _even(dst.w * cw), _even(dst.h * ch), int(round(dst.x * cw)), int(round(dst.y * ch))


@dataclass
class Graph:
    filter: str
    video_label: str
    audio_label: str | None
    duration: float


def _region_chain(region: Region, label_in: str, label_out: str, sw: int, sh: int) -> str:
    w, h, x, y = crop_box(region.src, region.dst, sw, sh)
    dw, dh, _, _ = dst_box(region.dst)
    chain = f"[{label_in}]crop={w}:{h}:{x}:{y},scale={dw}:{dh},setsar=1"
    if region.border:
        b = region.border
        chain += f",drawbox=x=0:y=0:w=iw:h=ih:color={region.border_color}:t={b}"
    return chain + f"[{label_out}]"


def build(ed: EditDecision, sw: int, sh: int, fps: float, has_audio: bool, ass_file: str | None) -> Graph:
    parts: list[str] = []
    ranges = [(a - ed.start, b - ed.start) for a, b in kept_ranges(ed)]
    duration = sum(b - a for a, b in ranges)

    # 1. Trim and join the kept ranges.
    if len(ranges) == 1:
        a, b = ranges[0]
        parts.append(f"[0:v]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[cut_v]")
        if has_audio:
            parts.append(f"[0:a]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS[cut_a]")
    else:
        n = len(ranges)
        parts.append(f"[0:v]split={n}" + "".join(f"[vs{i}]" for i in range(n)))
        if has_audio:
            parts.append(f"[0:a]asplit={n}" + "".join(f"[as{i}]" for i in range(n)))
        concat_in = ""
        for i, (a, b) in enumerate(ranges):
            parts.append(f"[vs{i}]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{i}]")
            concat_in += f"[v{i}]"
            if has_audio:
                fade_out = max(0.0, b - a - JOIN_FADE)
                parts.append(f"[as{i}]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS,"
                             f"afade=t=in:d={JOIN_FADE},afade=t=out:st={fade_out:.3f}:d={JOIN_FADE}[a{i}]")
                concat_in += f"[a{i}]"
        parts.append(f"{concat_in}concat=n={n}:v=1:a={1 if has_audio else 0}[cut_v]"
                     + ("[cut_a]" if has_audio else ""))

    # 2. Background, then the main picture, then the facecam on top.
    regions = [r for r in (ed.main, ed.facecam) if r is not None]
    covers_canvas = ed.main.dst.w >= 0.999 and ed.main.dst.h >= 0.999
    need_bg = not covers_canvas
    outs = (["bgsrc"] if need_bg else []) + [f"r{i}src" for i in range(len(regions))]
    parts.append(f"[cut_v]split={len(outs)}" + "".join(f"[{o}]" for o in outs))

    if need_bg:
        if ed.background == "blur":
            parts.append(f"[bgsrc]scale={WIDTH // 4}:{HEIGHT // 4}:force_original_aspect_ratio=increase,"
                         f"crop={WIDTH // 4}:{HEIGHT // 4},boxblur=10:2,eq=brightness=-0.12,"
                         f"scale={WIDTH}:{HEIGHT},setsar=1[base0]")
        else:
            parts.append(f"[bgsrc]scale=64:114,setsar=1,drawbox=x=0:y=0:w=iw:h=ih:"
                         f"color={ed.background_color}:t=fill,scale={WIDTH}:{HEIGHT}[base0]")
        base = "base0"
        first = 0
    else:
        parts.append(_region_chain(regions[0], "r0src", "base0", sw, sh))
        base, first = "base0", 1

    for i in range(first, len(regions)):
        parts.append(_region_chain(regions[i], f"r{i}src", f"r{i}", sw, sh))
        _, _, x, y = dst_box(regions[i].dst)
        parts.append(f"[{base}][r{i}]overlay={x}:{y}[base{i + 1}]")
        base = f"base{i + 1}"

    # 3. Captions and frame rate.
    tail = []
    if ass_file:
        tail.append(f"ass={ass_file}")
    if fps > 60.5:
        tail.append("fps=60")
    if tail:
        parts.append(f"[{base}]{','.join(tail)}[vout]")
        base = "vout"

    audio = None
    if has_audio:
        parts.append("[cut_a]loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000[aout]")
        audio = "aout"
    return Graph(";".join(parts), base, audio, duration)
