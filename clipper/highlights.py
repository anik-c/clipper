"""Decide which parts of the video become clips.

Two pickers share one pipeline:
  * heuristic - scores every candidate window from audio excitement and transcript cues.
  * Claude    - reads the timestamped transcript and picks/titles the moments; the
                heuristic then fills any slots Claude left empty.
"""

from __future__ import annotations

import math
import re

import numpy as np
from pydantic import BaseModel

from .models import Clip, Options, Segment
from .signals import HOP

AI_MODEL = "claude-opus-5-5"

HOOK_WORDS = re.compile(
    r"\b(no way|oh my god|omg|what the|holy|insane|crazy|unbelievable|let'?s go|wait|never|"
    r"secret|truth|honestly|biggest|worst|best|first time|can'?t believe|clutch|nobody|"
    r"everyone|the reason|here'?s (?:why|the thing)|imagine|literally|wtf|bro|dude|"
    r"won|lost|dead|killed|million|billion|mistake|crazy part|turns out)\b",
    re.I,
)
LAUGHTER = re.compile(r"\b(ha(?:ha)+|lol|lmao)\b|\[laugh", re.I)

WEIGHTS = {  # audio, text, speech density, opening hook
    "gaming": (0.60, 0.15, 0.05, 0.20),
    "stream": (0.40, 0.25, 0.15, 0.20),
    "podcast": (0.20, 0.40, 0.20, 0.20),
}
HASHTAGS = {
    "gaming": ["#gaming", "#gamingclips", "#gamer", "#shorts", "#fyp"],
    "stream": ["#livestream", "#streamer", "#clips", "#shorts", "#fyp"],
    "podcast": ["#podcast", "#podcastclips", "#shorts", "#fyp"],
}


def detect_content_type(segments: list[Segment], duration: float) -> str:
    """Guess from how much talking there is."""
    words = sum(len(s.words) or len(s.text.split()) for s in segments)
    wpm = words / max(duration / 60, 0.1)
    if wpm >= 100:
        return "podcast"
    if wpm < 40:
        return "gaming"
    return "stream"


def text_score(text: str) -> float:
    score = (
        0.25 * len(HOOK_WORDS.findall(text))
        + 0.20 * text.count("!")
        + 0.15 * text.count("?")
        + 0.30 * len(LAUGHTER.findall(text))
        + (0.10 if re.search(r"\d", text) else 0.0)
    )
    return min(1.0, score)


class _Tracks:
    """Per-second feature tracks with prefix sums for fast window means."""

    def __init__(self, segments: list[Segment], excite: np.ndarray, duration: float):
        n = max(1, math.ceil(duration))
        per_second = int(round(1 / HOP))
        ex = np.zeros(n * per_second, dtype=np.float32)
        ex[:min(len(excite), len(ex))] = excite[:len(ex)]
        self.ex = ex.reshape(n, per_second).mean(axis=1)

        self.tx = np.zeros(n, dtype=np.float32)
        self.sp = np.zeros(n, dtype=np.float32)
        for seg in segments:
            a, b = int(seg.start), min(n, int(math.ceil(seg.end)))
            self.tx[a:b] = np.maximum(self.tx[a:b], text_score(seg.text))
            for w in seg.words:
                if int(w.start) < n:
                    self.sp[int(w.start)] += 1
        self.sp = np.clip(self.sp / 4.0, 0, 1)  # ~4 words/second is fast talking

        self.peak = np.convolve(self.ex, np.ones(5) / 5, mode="same")
        self._sums = {k: np.concatenate([[0.0], np.cumsum(getattr(self, k), dtype=np.float64)])
                      for k in ("ex", "tx", "sp")}
        self.n = n

    def mean(self, key: str, a: float, b: float) -> float:
        i, j = max(0, int(a)), min(self.n, max(int(a) + 1, int(math.ceil(b))))
        if j <= i:
            return 0.0
        return float(self._sums[key][j] - self._sums[key][i]) / (j - i)

    def score(self, a: float, b: float, weights: tuple[float, float, float, float]) -> float:
        wa, wt, ws, wh = weights
        i, j = max(0, int(a)), min(self.n, max(int(a) + 1, int(math.ceil(b))))
        audio = 0.5 * self.mean("ex", a, b) + 0.5 * float(self.peak[i:j].max(initial=0.0))
        hook = max(self.mean("ex", a, a + 3), self.mean("tx", a, a + 5))
        return wa * audio + wt * self.mean("tx", a, b) + ws * self.mean("sp", a, b) + wh * hook


def _boundaries(segments: list[Segment], duration: float) -> tuple[list[float], list[float]]:
    """Places a clip may start/end: phrase edges, plus a 2 s grid where nobody is talking."""
    starts = [max(0.0, s.start - 0.15) for s in segments]
    ends = [min(duration, s.end + 0.25) for s in segments]
    spans = [(s.start, s.end) for s in segments]
    idx = 0
    t = 0.0
    while t < duration:
        while idx < len(spans) and spans[idx][1] < t:
            idx += 1
        if idx >= len(spans) or t < spans[idx][0]:  # not inside speech
            starts.append(t)
            ends.append(t)
        t += 2.0
    ends.append(duration)
    return sorted(set(starts)), sorted(set(ends))


def _overlaps(a: Clip, b: Clip, gap: float = 2.0) -> bool:
    return a.start < b.end + gap and b.start < a.end + gap


def _fallback_text(clip: Clip, segments: list[Segment], content_type: str) -> None:
    """Title/description from the transcript when no model wrote them."""
    inside = [s for s in segments if s.end > clip.start and s.start < clip.end]
    if inside:
        best = max(inside[:3], key=lambda s: (text_score(s.text), -s.start))  # the opening is the hook
        title = best.text.strip()
        if len(title) > 60:
            title = title[:60].rsplit(" ", 1)[0] + "…"
        clip.title = title
        clip.description = " ".join(s.text.strip() for s in inside)[:200].strip()
    else:
        m, s = divmod(int(clip.start), 60)
        clip.title = f"Highlight at {m}:{s:02d}"
        clip.description = ""
    clip.hashtags = list(HASHTAGS[content_type])


def heuristic_candidates(
    segments: list[Segment], excite: np.ndarray, duration: float, opt: Options, content_type: str
) -> list[Clip]:
    """Every plausible window, best first."""
    if duration <= opt.min_seconds:
        return [Clip(0.0, duration, 50.0, reason="The whole video fits in one short.")]

    tracks = _Tracks(segments, excite, duration)
    weights = WEIGHTS[content_type]
    starts, ends = _boundaries(segments, duration)
    ends_arr = np.array(ends)
    # A thought that begins after a pause, or ends before one, stands on its own better.
    after_pause = {max(0.0, s.start - 0.15) for prev, s in zip([None, *segments], segments)
                   if prev is None or s.start - prev.end >= 0.7}
    before_pause = {min(duration, s.end + 0.25) for s, nxt in zip(segments, [*segments[1:], None])
                    if nxt is None or nxt.start - s.end >= 0.7}
    out: list[Clip] = []
    for start in starts:
        lo = np.searchsorted(ends_arr, start + opt.min_seconds, side="left")
        hi = np.searchsorted(ends_arr, start + opt.max_seconds, side="right")
        bonus = 0.05 if start in after_pause else 0.0
        for end in ends_arr[lo:hi]:
            end = float(end)
            score = tracks.score(start, end, weights) + bonus + (0.03 if end in before_pause else 0.0)
            out.append(Clip(start, end, score))
    out.sort(key=lambda c: c.score, reverse=True)
    for clip in out:
        clip.score = round(min(100.0, clip.score * 100), 1)
    return out


def _select(candidates: list[Clip], taken: list[Clip], count: int) -> list[Clip]:
    picked: list[Clip] = []
    for cand in candidates:
        if len(picked) >= count:
            break
        if not any(_overlaps(cand, other) for other in taken + picked):
            picked.append(cand)
    return picked


# --------------------------------------------------------------------------- Claude


class _AIClip(BaseModel):
    start: float
    end: float
    title: str
    description: str
    hashtags: list[str]
    score: int
    reason: str


class _AIClips(BaseModel):
    clips: list[_AIClip]


_SYSTEM = """You are a short-form video editor who cuts long recordings into YouTube Shorts, \
Instagram Reels and Facebook Reels. You are given a timestamped transcript of one video and pick \
the moments most likely to hold a cold viewer who has never seen the source.

What makes a moment work as a short:
- It opens on a hook: the first three seconds contain a surprising claim, a question, a reaction \
or the start of the action. Never open on filler, a greeting or the tail of a previous thought.
- It is self-contained: a stranger understands it with no other context.
- It pays off: the clip ends right after the punchline, answer, reveal or play, not before it \
and not long after.
- It carries emotion or value: funny, shocking, tense, impressive, controversial or useful.

Transcript lines look like `[start-end] text`, times in seconds. A `(LOUD)` tag means the audio \
there is much louder than the rest of the video (shouting, laughter, hype, in-game action). For \
gameplay, loud stretches usually mark the best moments even when little is said.

Choose start times at the beginning of a line and end times at the end of a line. Clips must not \
overlap. Order them best first. For each clip write:
- title: a scroll-stopping on-screen headline, at most 60 characters, no hashtags, no quotes.
- description: a one or two sentence caption for the post.
- hashtags: 4 to 6 relevant hashtags, each starting with #.
- score: 0-100, your honest estimate of how well it will perform relative to typical shorts.
- reason: one sentence on why this moment works."""


def _transcript_for_prompt(segments: list[Segment], tracks: _Tracks) -> str:
    lines = []
    for seg in segments:
        loud = " (LOUD)" if tracks.mean("ex", seg.start, seg.end) >= 0.55 else ""
        lines.append(f"[{seg.start:.1f}-{seg.end:.1f}]{loud} {seg.text}")
    return "\n".join(lines)


def _snap(value: float, options: list[float], tolerance: float = 3.0) -> float:
    if not options:
        return value
    nearest = min(options, key=lambda o: abs(o - value))
    return nearest if abs(nearest - value) <= tolerance else value


def _fit_duration(clip: Clip, segments: list[Segment], duration: float, opt: Options) -> None:
    """Pull a model-chosen clip inside the allowed length, preferring phrase edges."""
    clip.start = max(0.0, min(clip.start, duration))
    clip.end = max(clip.start, min(clip.end, duration))
    ends = [min(duration, s.end + 0.25) for s in segments]
    if clip.duration > opt.max_seconds:
        fitting = [e for e in ends if clip.start + opt.min_seconds <= e <= clip.start + opt.max_seconds]
        clip.end = max(fitting) if fitting else clip.start + opt.max_seconds
    elif clip.duration < opt.min_seconds:
        fitting = [e for e in ends if clip.start + opt.min_seconds <= e <= clip.start + opt.max_seconds]
        clip.end = min(fitting) if fitting else clip.start + opt.min_seconds
        if clip.end > duration:  # ran off the end of the video: grow backwards instead
            clip.end = duration
            clip.start = max(0.0, duration - opt.min_seconds)


def ai_pick(
    segments: list[Segment], tracks: _Tracks, duration: float, opt: Options, content_type: str
) -> list[Clip]:
    """Ask Claude for the best moments. Raises anthropic errors to the caller."""
    import anthropic

    client = anthropic.Anthropic()
    request = (
        f"Content type: {content_type}. Video length: {duration:.0f} seconds.\n"
        f"Pick the {opt.num_clips} best clips (fewer if the video does not have that many good "
        f"moments). Each must be between {opt.min_seconds:.0f} and {opt.max_seconds:.0f} seconds long.\n\n"
        f"<transcript>\n{_transcript_for_prompt(segments, tracks)}\n</transcript>"
    )
    response = client.beta.messages.parse(
        model=AI_MODEL,
        max_tokens=16000,
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",  # if a safety classifier declines, the API retries on a fallback model
        output_config={"effort": "medium"},
        system=_SYSTEM,
        messages=[{"role": "user", "content": request}],
        output_format=_AIClips,
    )
    if response.stop_reason == "refusal":
        raise RuntimeError("The model declined to analyse this transcript.")
    if response.stop_reason == "max_tokens" or response.parsed_output is None:
        raise RuntimeError("The model's answer was cut off before it finished.")

    starts = [max(0.0, s.start - 0.15) for s in segments]
    ends = [min(duration, s.end + 0.25) for s in segments]
    clips: list[Clip] = []
    for item in response.parsed_output.clips:
        clip = Clip(
            start=_snap(item.start, starts),
            end=_snap(item.end, ends),
            score=float(max(0, min(100, item.score))),
            title=item.title.strip().strip('"')[:80],
            description=item.description.strip(),
            hashtags=[h if h.startswith("#") else f"#{h}" for h in (t.strip() for t in item.hashtags) if h][:8],
            reason=item.reason.strip(),
            picked_by="ai",
        )
        _fit_duration(clip, segments, duration, opt)
        if clip.duration >= min(opt.min_seconds, duration) - 0.5 and not any(_overlaps(clip, c, 0) for c in clips):
            clips.append(clip)
    return clips[:opt.num_clips]


# --------------------------------------------------------------------------- entry point


def pick_clips(
    segments: list[Segment], excite: np.ndarray, duration: float, opt: Options, content_type: str
) -> tuple[list[Clip], str | None]:
    """Returns the clips (best first) and an optional note for the user."""
    note = None
    clips: list[Clip] = []
    if opt.ai != "off" and segments and duration > opt.min_seconds:
        import anthropic

        try:
            clips = ai_pick(segments, _Tracks(segments, excite, duration), duration, opt, content_type)
        except (anthropic.AnthropicError, TypeError, RuntimeError) as err:
            # TypeError is what the SDK raises when no credentials are configured.
            if opt.ai == "on":
                raise RuntimeError(f"AI clip selection failed: {err}") from err
            if isinstance(err, TypeError):
                note = ("No Anthropic credentials found (set ANTHROPIC_API_KEY), so clips were "
                        "picked by the built-in audio/transcript scoring instead of Claude.")
            else:
                note = f"Claude selection failed ({err}); used the built-in scoring instead."
    elif opt.ai == "on" and not segments:
        note = "No speech was found, so AI selection was skipped and audio scoring was used."

    if len(clips) < opt.num_clips:
        extra = _select(heuristic_candidates(segments, excite, duration, opt, content_type),
                        clips, opt.num_clips - len(clips))
        for clip in extra:
            _fallback_text(clip, segments, content_type)
            if not clip.reason:
                clip.reason = "High audio energy and transcript cues compared with the rest of the video."
        clips += extra
    return clips, note
