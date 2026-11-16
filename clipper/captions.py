"""Burned-in captions: short word groups with the spoken word highlighted (ASS format)."""

from __future__ import annotations

import re

from .models import Segment, Word

WIDTH, HEIGHT = 1080, 1920
FONT = "Montserrat Black"  # libass falls back to another bold face if this is missing
MAX_WORDS = 3
MAX_CHARS = 18
HIGHLIGHT = "&H00E5FF&"  # ASS colours are BGR: this is yellow
WHITE = "&HFFFFFF&"

_HEADER = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Caption,{FONT},88,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,7,3,2,70,70,560,1
Style: Title,{FONT},62,&H00FFFFFF,&H00FFFFFF,&H00000000,&H96000000,-1,0,0,0,100,100,0,0,1,6,2,8,80,80,190,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def _time(seconds: float) -> str:
    cs = max(0, round(seconds * 100))
    h, rest = divmod(cs, 360000)
    m, rest = divmod(rest, 6000)
    s, cs = divmod(rest, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _clean(text: str) -> str:
    """Caption-style word: upper case, no edge punctuation, nothing libass treats as markup."""
    text = re.sub(r"[{}\\\n\r]", "", text)
    return text.strip(" \t.,;:!?\"“”()[]-–—…").upper()


def _escape(text: str) -> str:
    return re.sub(r"[{}\\]", "", text).replace("\n", " ").strip()


def clip_words(segments: list[Segment], start: float, end: float) -> list[Word]:
    """Words spoken inside [start, end], re-timed so the clip begins at zero."""
    out = []
    for seg in segments:
        if seg.end < start or seg.start > end:
            continue
        for w in seg.words:
            if w.start >= start - 0.05 and w.start < end:
                text = _clean(w.text)
                if text:
                    out.append(Word(max(0.0, w.start - start), min(end, w.end) - start, text))
    return out


def group_words(words: list[Word]) -> list[list[Word]]:
    groups: list[list[Word]] = []
    current: list[Word] = []
    for w in words:
        chars = sum(len(x.text) + 1 for x in current) + len(w.text)
        gap = w.start - current[-1].end if current else 0.0
        if current and (len(current) >= MAX_WORDS or chars > MAX_CHARS or gap > 0.6):
            groups.append(current)
            current = []
        current.append(w)
    if current:
        groups.append(current)
    return groups


def build_ass(words: list[Word], duration: float, title: str = "", title_seconds: float | None = None) -> str:
    """ASS subtitle file for one clip. `title_seconds=None` keeps the title up for the whole clip."""
    lines = [_HEADER]
    if title:
        shown = duration if title_seconds is None else min(duration, title_seconds)
        lines.append(f"Dialogue: 1,{_time(0)},{_time(shown)},Title,,0,0,0,,{{\\fad(150,200)}}{_escape(title)}\n")

    groups = group_words(words)
    for gi, group in enumerate(groups):
        next_start = groups[gi + 1][0].start if gi + 1 < len(groups) else duration
        group_end = min(max(group[-1].end, group[-1].start + 0.2) + 0.25, next_start, duration)
        for wi, word in enumerate(group):
            begin = word.start
            finish = group[wi + 1].start if wi + 1 < len(group) else group_end
            if finish <= begin:
                continue
            parts = [f"{{\\c{HIGHLIGHT}}}{w.text}{{\\c{WHITE}}}" if i == wi else w.text
                     for i, w in enumerate(group)]
            pop = "{\\fscx88\\fscy88\\t(0,90,\\fscx100\\fscy100)}" if wi == 0 else ""
            lines.append(f"Dialogue: 0,{_time(begin)},{_time(finish)},Caption,,0,0,0,,{pop}{' '.join(parts)}\n")
    return "".join(lines)
