"""Shared data types."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Literal

from pydantic import BaseModel, Field, model_validator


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

    @property
    def duration(self) -> float:
        return self.end - self.start


class Options(BaseModel):
    """Everything a user can tune for one run."""

    num_clips: int = Field(5, ge=1, le=30)
    min_seconds: float = Field(20, ge=5, le=170)
    max_seconds: float = Field(60, ge=10, le=180)
    content_type: Literal["auto", "gaming", "podcast", "stream"] = "auto"
    layout: Literal["auto", "fill", "square", "fit"] = "auto"
    captions: bool = True
    whisper_model: str = "base"
    language: str | None = None
    ai: Literal["auto", "on", "off"] = "auto"

    @model_validator(mode="after")
    def _check_range(self) -> "Options":
        if self.max_seconds < self.min_seconds:
            raise ValueError("max_seconds must be at least min_seconds")
        return self
