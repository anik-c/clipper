import numpy as np
import pytest

from clipper import captions, highlights, signals
from clipper.models import Options, Segment, Word
from clipper.transcribe import to_sentences


def _segment(start, text, per_word=0.4):
    words = [Word(round(start + i * per_word, 2), round(start + (i + 1) * per_word - 0.05, 2), w)
             for i, w in enumerate(text.split())]
    return Segment(start, words[-1].end, text, words)


def _talk(duration, exciting_at):
    """A flat monologue with one obviously better stretch."""
    segments, t = [], 0.0
    while t < duration - 4:
        hot = exciting_at <= t < exciting_at + 25
        text = "No way! This is insane, I can't believe it!" if hot else "Then we looked at the next item."
        segments.append(_segment(t, text))
        t = segments[-1].end + 0.9
    excite = np.zeros(int(duration / signals.HOP), dtype=np.float32)
    excite[int(exciting_at / signals.HOP):int((exciting_at + 25) / signals.HOP)] = 0.9
    return segments, excite


def test_excitement_marks_the_loud_part():
    db = np.full(400, -40.0, dtype=np.float32)
    db[200:220] = -15.0
    ex = signals.excitement(db)
    assert ex[205:218].min() > 0.5
    assert ex[:190].max() < 0.1


def test_excitement_handles_silence_and_empty_audio():
    assert len(signals.excitement(np.zeros(0, dtype=np.float32))) == 0
    assert signals.excitement(np.full(50, -100.0, dtype=np.float32)).max() == 0


def test_sentences_split_on_punctuation_not_abbreviations():
    seg = _segment(0, "Dr. Smith said hello. Then he left! Why")
    assert [s.text for s in to_sentences([seg])] == ["Dr. Smith said hello.", "Then he left!", "Why"]


def test_picks_the_exciting_stretch_first_within_length_limits():
    segments, excite = _talk(300, exciting_at=120)
    opt = Options(num_clips=3, min_seconds=15, max_seconds=40, ai="off")
    clips, note = highlights.pick_clips(segments, excite, 300, opt, "stream")
    assert note is None and len(clips) == 3
    assert 110 <= clips[0].start <= 135
    for clip in clips:
        assert 15 <= clip.duration <= 40.5
        assert clip.title and clip.hashtags
    ordered = sorted(clips, key=lambda c: c.start)
    assert all(a.end <= b.start for a, b in zip(ordered, ordered[1:]))


def test_video_without_speech_still_gets_clips():
    excite = np.zeros(600, dtype=np.float32)
    excite[300:340] = 1.0
    clips, _ = highlights.pick_clips([], excite, 300, Options(num_clips=2, ai="off"), "gaming")
    assert len(clips) == 2
    assert clips[0].start <= 170 and clips[0].end >= 150
    assert clips[0].title.startswith("Highlight at")


def test_short_video_becomes_one_clip():
    clips, _ = highlights.pick_clips([], np.zeros(20, dtype=np.float32), 10, Options(ai="off"), "gaming")
    assert [(c.start, c.end) for c in clips] == [(0.0, 10)]


def test_ai_auto_falls_back_without_credentials(monkeypatch):
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", "/nonexistent")
    monkeypatch.setenv("HOME", "/nonexistent")
    segments, excite = _talk(120, exciting_at=40)
    clips, note = highlights.pick_clips(segments, excite, 120, Options(num_clips=1, ai="auto"), "podcast")
    assert len(clips) == 1 and clips[0].picked_by == "heuristic"
    assert note and "built-in" in note


def test_model_clip_is_fitted_to_length_limits():
    segments, _ = _talk(200, exciting_at=50)
    opt = Options(min_seconds=20, max_seconds=40)
    too_long = highlights.Clip(10.0, 150.0, 80)
    highlights._fit_duration(too_long, segments, 200, opt)
    assert 20 <= too_long.duration <= 40
    too_short = highlights.Clip(190.0, 195.0, 80)
    highlights._fit_duration(too_short, segments, 200, opt)
    assert too_short.end <= 200 and too_short.duration >= 19.9


def test_captions_highlight_each_word_and_strip_markup():
    seg = _segment(100, "Hello {evil} world, this is great!")
    words = captions.clip_words([seg], 100, 110)
    assert [w.text for w in words] == ["HELLO", "EVIL", "WORLD", "THIS", "IS", "GREAT"]
    assert words[0].start == 0
    ass = captions.build_ass(words, 10, title="My {title}")
    events = [line for line in ass.splitlines() if line.startswith("Dialogue: 0")]
    assert len(events) == len(words)
    assert "My title" in ass and "{evil}" not in ass
    assert all(line.count(captions.HIGHLIGHT) == 1 for line in events)


def test_options_reject_inverted_range():
    with pytest.raises(ValueError):
        Options(min_seconds=50, max_seconds=30)
