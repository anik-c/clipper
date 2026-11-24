"""EditDecision -> ffmpeg filtergraph. Pure functions, no I/O, so they are easy to test.

The input is opened with `-ss <edit start>`, so every time here is relative to the clip start.
"""

from __future__ import annotations

from dataclasses import dataclass

from .models import EditDecision, Effects, Rect, Region, kept_ranges

WIDTH, HEIGHT = 1080, 1920
JOIN_FADE = 0.03  # seconds of audio fade at each cut, so joins do not click

# Effects. The editor preview (editor.js) draws the same things from these numbers.
FADE = 0.4             # seconds of fade in / out
VIGNETTE_ANGLE = 0.65  # ffmpeg vignette: brightness falls to cos(angle * r / r_corner) ** 4
SLOW_ZOOM = 0.10       # slow push-in: 1.0x at the start to 1.10x at the end
PUNCH_ZOOM = 0.15      # punch-in: alternate 1.0x / 1.15x
PUNCH_EVERY = 4.0      # seconds between punch-ins inside a stretch without cuts
PROGRESS_HEIGHT = 14   # px


def _mul(a: list[float], b: list[float]) -> list[float]:
    """3x3 row-major product a @ b (apply b first)."""
    return [sum(a[r * 3 + k] * b[k * 3 + c] for k in range(3)) for r in range(3) for c in range(3)]


def _saturate(s: float) -> list[float]:  # same matrix as CSS saturate()
    return [.2126 + .7874 * s, .7152 - .7152 * s, .0722 - .0722 * s,
            .2126 - .2126 * s, .7152 + .2848 * s, .0722 - .0722 * s,
            .2126 - .2126 * s, .7152 - .7152 * s, .0722 + .9278 * s]


def _sepia(a: float) -> list[float]:  # CSS sepia()
    full = [.393, .769, .189, .349, .686, .168, .272, .534, .131]
    eye = [1, 0, 0, 0, 1, 0, 0, 0, 1]
    return [e + (f - e) * a for e, f in zip(eye, full)]


def _gain(r: float, g: float, b: float) -> list[float]:
    return [r, 0, 0, 0, g, 0, 0, 0, b]


# Colour looks: an RGB matrix, then contrast around mid-grey (like CSS contrast()).
LOOKS: dict[str, dict] = {
    "vivid": {"label": "Vivid", "matrix": _saturate(1.4), "contrast": 1.08},
    "warm": {"label": "Warm", "matrix": _mul(_gain(1.08, 1.0, 0.86), _saturate(1.1)), "contrast": 1.04},
    "cool": {"label": "Cool", "matrix": _mul(_gain(0.9, 1.0, 1.1), _saturate(1.05)), "contrast": 1.04},
    "bw": {"label": "Black & white", "matrix": _saturate(0), "contrast": 1.2},
    "vintage": {"label": "Vintage", "matrix": _mul(_saturate(0.85), _sepia(0.45)), "contrast": 0.88},
    "moody": {"label": "Moody", "matrix": _mul(_gain(0.95, 1.0, 1.06), _saturate(0.72)), "contrast": 1.18},
}


def look_filter(name: str) -> str | None:
    look = LOOKS.get(name)
    if look is None:
        return None
    m = look["matrix"]
    keys = ("rr", "rg", "rb", "gr", "gg", "gb", "br", "bg", "bb")
    chain = "colorchannelmixer=" + ":".join(f"{k}={v:.4f}" for k, v in zip(keys, m))
    c = look["contrast"]
    if abs(c - 1) > 1e-6:
        expr = f"(val-127.5)*{c:.3f}+127.5"  # lutrgb clips to 0..255 itself
        chain += f",lutrgb=r={expr}:g={expr}:b={expr}"
    return chain


def punch_segments(lengths: list[float]) -> list[tuple[float, float]]:
    """Output-time spans shown punched in: zoom toggles at every cut and every ~PUNCH_EVERY
    seconds inside a long stretch, starting zoomed out."""
    bounds, t = [0.0], 0.0
    for length in lengths:
        n = max(1, round(length / PUNCH_EVERY))
        bounds += [t + length * i / n for i in range(1, n + 1)]
        t += length
    return [(bounds[i], bounds[i + 1]) for i in range(1, len(bounds) - 1, 2)]


def zoom_expr(fx: Effects, lengths: list[float], fps: float) -> str | None:
    """zoompan `z` as a function of output time (`on / fps`)."""
    duration = sum(lengths)
    t = f"on/{fps:.4f}"
    if fx.zoom == "slow":
        return f"1+{SLOW_ZOOM}*min({t}/{duration:.3f},1)"
    if fx.zoom == "punch":
        spans = punch_segments(lengths)
        if not spans:
            return None
        terms = "+".join(f"between({t},{a:.3f},{b - 0.001:.3f})" for a, b in spans)
        return f"1+{PUNCH_ZOOM}*({terms})"
    return None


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

    # 3. Frame rate, whole-frame effects, then captions on top.
    fx = ed.effects
    out_fps = 60.0 if fps > 60.5 else fps if fps >= 1 else 30.0
    tail = []
    zoom = zoom_expr(fx, [b - a for a, b in ranges], out_fps)
    if zoom:
        # zoompan counts output frames, so feed it a constant frame rate.
        tail.append(f"fps={out_fps:.4f},zoompan=z='{zoom}':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2'"
                    f":d=1:s={WIDTH}x{HEIGHT}:fps={out_fps:.4f},setsar=1")
    elif fps > 60.5:
        tail.append("fps=60")
    look = look_filter(fx.look)
    if look:
        tail.append(look)
    if fx.vignette:
        tail.append(f"vignette=angle={VIGNETTE_ANGLE}")
    if ass_file:
        tail.append(f"ass={ass_file}")
    if tail:
        parts.append(f"[{base}]{','.join(tail)}[fx]")
        base = "fx"

    if fx.progress != "off":
        y = 0 if fx.progress == "top" else HEIGHT - PROGRESS_HEIGHT
        parts.append(f"color=c={fx.progress_color}:s={WIDTH}x{PROGRESS_HEIGHT}:r={out_fps:.4f}"
                     f":d={duration + 1:.3f}[barsrc]")
        parts.append(f"[{base}][barsrc]overlay=x='-w+w*t/{duration:.3f}':y={y}:eval=frame:shortest=1[bar]")
        base = "bar"
    if fx.fade:
        d = min(FADE, duration / 4)
        parts.append(f"[{base}]fade=t=in:st=0:d={d:.3f},fade=t=out:st={duration - d:.3f}:d={d:.3f}[faded]")
        base = "faded"

    audio = None
    if has_audio:
        chain = "[cut_a]loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000"
        if fx.fade:
            d = min(FADE, duration / 4)
            chain += f",afade=t=in:st=0:d={d:.3f},afade=t=out:st={duration - d:.3f}:d={d:.3f}"
        parts.append(chain + "[aout]")
        audio = "aout"
    return Graph(";".join(parts), base, audio, duration)
