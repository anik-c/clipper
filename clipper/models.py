"""Shared data types."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

LAYOUTS = ("fill", "fit", "square", "facecam_top", "facecam_bottom", "facecam_pip")
Color = str  # "#RRGGBB"
_HEX = re.compile(r"#[0-9A-Fa-f]{6}")


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    """One transcribed phrase, roughly a sentence."""

    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Segment":
        return cls(d["start"], d["end"], d["text"], [Word(**w) for w in d.get("words", [])])


@dataclass
class Clip:
    start: float
    end: float
    score: float  # 0-100
    title: str = ""
    description: str = ""
    hashtags: list[str] = field(default_factory=list)
    reason: str = ""
    picked_by: str = "heuristic"  # "ai" or "heuristic"
    ai_model: str | None = None  # provider:model that picked it, when picked_by == "ai"

    @property
    def duration(self) -> float:
        return self.end - self.start


class Options(BaseModel):
    """Everything a user can tune for one run."""

    num_clips: int = Field(5, ge=1, le=30)
    min_seconds: float = Field(20, ge=5, le=170)
    max_seconds: float = Field(60, ge=10, le=180)
    content_type: Literal["auto", "gaming", "podcast", "stream"] = "auto"
    layout: Literal["auto", "fill", "fit", "square", "facecam_top", "facecam_bottom", "facecam_pip"] = "auto"
    captions: bool = True
    whisper_model: str = "base"
    language: str | None = None
    ai: Literal["auto", "on", "off"] = "auto"
    llm: str | None = None  # provider:model, e.g. "openai:<model>"; None: $CLIPPER_LLM or Claude
    auto_render: bool = True  # False: stop after analysis so every clip can be edited first

    @field_validator("llm")
    @classmethod
    def _check_llm(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        from .llm import parse_spec

        return parse_spec(value).label  # raises ValueError with a readable message

    @model_validator(mode="after")
    def _check_range(self) -> "Options":
        if self.max_seconds < self.min_seconds:
            raise ValueError("max_seconds must be at least min_seconds")
        return self


# --------------------------------------------------------------------------- clip editing
# Geometry is normalized (0..1) so one edit works for the source, the low-res proxy and
# any output size. The 9:16 canvas is 1080x1920.


def _color(value: str) -> str:
    if not _HEX.fullmatch(value):
        raise ValueError("colours must look like #RRGGBB")
    return value.upper()


class Rect(BaseModel):
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    w: float = Field(gt=0.01, le=1)
    h: float = Field(gt=0.01, le=1)

    @model_validator(mode="after")
    def _inside(self) -> "Rect":
        # Nudge tiny float overshoot from dragging back inside instead of rejecting it.
        self.w, self.h = min(self.w, 1.0), min(self.h, 1.0)
        self.x, self.y = min(self.x, 1.0 - self.w), min(self.y, 1.0 - self.h)
        return self


class Region(BaseModel):
    """`src` is the part of the source frame to show; it is cropped further (centred) to the
    shape of `dst`, the box it fills on the canvas, so nothing is ever stretched."""

    src: Rect
    dst: Rect
    border: int = Field(0, ge=0, le=40)
    border_color: Color = "#FFFFFF"

    _check_color = field_validator("border_color")(classmethod(lambda cls, v: _color(v)))


class CaptionStyle(BaseModel):
    enabled: bool = True
    font: str = "Montserrat Black"
    size: int = Field(88, ge=24, le=200)
    color: Color = "#FFFFFF"
    highlight: Color = "#FFE500"
    outline_color: Color = "#000000"
    outline: int = Field(7, ge=0, le=20)
    shadow: int = Field(3, ge=0, le=20)
    y: float = Field(0.70, ge=0.05, le=0.95)  # vertical centre of the caption on the canvas
    max_words: int = Field(3, ge=1, le=8)
    uppercase: bool = True
    censor: bool = True  # mask profanity as f***, s*** in burned-in captions
    animation: Literal["pop", "bounce", "none"] = "pop"

    _check_color = field_validator("color", "highlight", "outline_color")(classmethod(lambda cls, v: _color(v)))


class TitleStyle(BaseModel):
    enabled: bool = True
    text: str = Field("", max_length=200)
    font: str = "Montserrat Black"
    size: int = Field(62, ge=24, le=160)
    color: Color = "#FFFFFF"
    outline_color: Color = "#000000"
    outline: int = Field(6, ge=0, le=20)
    y: float = Field(0.10, ge=0.03, le=0.95)
    seconds: float | None = Field(4.0, ge=0.5, le=180)  # None: whole clip

    _check_color = field_validator("color", "outline_color")(classmethod(lambda cls, v: _color(v)))


LOOKS = ("none", "vivid", "warm", "cool", "bw", "vintage", "moody")


class Effects(BaseModel):
    """Whole-frame effects. Captions and the title are drawn on top, so the colour look,
    vignette and zoom never touch the text."""

    look: Literal["none", "vivid", "warm", "cool", "bw", "vintage", "moody"] = "none"
    vignette: bool = False
    zoom: Literal["none", "slow", "punch"] = "none"  # slow push-in, or punch-ins that alternate
    fade: bool = False  # fade in from and out to black (picture and sound)
    progress: Literal["off", "top", "bottom"] = "off"  # a bar that fills as the clip plays
    progress_color: Color = "#FFE500"

    _check_color = field_validator("progress_color")(classmethod(lambda cls, v: _color(v)))


class EditDecision(BaseModel):
    """Everything needed to render one clip. Analysis writes a default; the editor changes it."""

    start: float = Field(ge=0)
    end: float
    cuts: list[tuple[float, float]] = []  # source-time ranges removed from inside start..end
    layout: Literal["fill", "fit", "square", "facecam_top", "facecam_bottom", "facecam_pip", "custom"] = "fill"
    background: Literal["blur", "color"] = "blur"
    background_color: Color = "#000000"
    main: Region
    facecam: Region | None = None
    captions: CaptionStyle = CaptionStyle()
    title: TitleStyle = TitleStyle()
    effects: Effects = Effects()

    _check_color = field_validator("background_color")(classmethod(lambda cls, v: _color(v)))

    @model_validator(mode="after")
    def _normalize(self) -> "EditDecision":
        if self.end - self.start < 1.0:
            raise ValueError("a clip must be at least 1 second long")
        self.cuts = merge_ranges([(max(a, self.start), min(b, self.end)) for a, b in self.cuts])
        if sum(b - a for a, b in kept_ranges(self)) < 1.0:
            raise ValueError("cuts leave less than 1 second of the clip")
        return self

    @property
    def duration(self) -> float:
        return sum(b - a for a, b in kept_ranges(self))


def merge_ranges(ranges: list[tuple[float, float]], min_len: float = 0.05) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for a, b in sorted((round(a, 3), round(b, 3)) for a, b in ranges if b - a >= min_len):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def kept_ranges(ed: EditDecision) -> list[tuple[float, float]]:
    """The parts of [start, end] that survive the cuts, in source time."""
    kept, t = [], ed.start
    for a, b in ed.cuts:
        if a - t >= 0.05:
            kept.append((t, a))
        t = max(t, b)
    if ed.end - t >= 0.05:
        kept.append((t, ed.end))
    return kept


def source_to_output(t: float, ranges: list[tuple[float, float]]) -> float | None:
    """Clip time of source time `t`, or None if `t` was cut out."""
    offset = 0.0
    for a, b in ranges:
        if a <= t < b:
            return offset + t - a
        offset += b - a
    return None
