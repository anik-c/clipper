import types

import numpy as np
import pytest

from clipper import captions, facecam, filtergraph, highlights, layouts, llm, media, render, signals
from clipper.models import (LOOKS, CaptionStyle, EditDecision, Effects, Options, Rect, Region, Segment, TitleStyle, Word,
                            kept_ranges, source_to_output)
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
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "CLIPPER_LLM"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", "/nonexistent")
    monkeypatch.setenv("HOME", "/nonexistent")
    segments, excite = _talk(120, exciting_at=40)
    clips, note = highlights.pick_clips(segments, excite, 120, Options(num_clips=1, ai="auto"), "podcast")
    assert len(clips) == 1 and clips[0].picked_by == "heuristic"
    assert note and "built-in" in note


def test_ai_auto_falls_back_without_openai_key(monkeypatch):
    for var in ("OPENAI_API_KEY", "CLIPPER_LLM_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    segments, excite = _talk(120, exciting_at=40)
    opt = Options(num_clips=1, ai="auto", llm="openai:some-model")
    clips, note = highlights.pick_clips(segments, excite, 120, opt, "podcast")
    assert clips[0].picked_by == "heuristic" and "OPENAI_API_KEY" in note
    with pytest.raises(RuntimeError):
        highlights.pick_clips(segments, excite, 120, opt.model_copy(update={"ai": "on"}), "podcast")


def test_llm_spec_parsing(monkeypatch):
    monkeypatch.delenv("CLIPPER_LLM", raising=False)
    assert llm.parse_spec().label == llm.DEFAULT_LLM
    assert llm.parse_spec("anthropic").model == llm.DEFAULT_LLM.split(":")[1]
    spec = llm.parse_spec("Ollama:llama3.2:3b")
    assert (spec.provider, spec.model) == ("ollama", "llama3.2:3b")
    monkeypatch.setenv("CLIPPER_LLM", "gemini:some-model")
    assert llm.parse_spec().provider == "gemini"
    for bad in ("nosuch:model", "openai"):
        with pytest.raises(ValueError):
            llm.parse_spec(bad)
    with pytest.raises(ValueError):
        Options(llm="nosuch:model")


def test_openai_compatible_answer_is_parsed(monkeypatch):
    """The OpenAI-compatible path tolerates reasoning tags and code fences around the JSON."""
    import openai

    content = ('<think>hmm</think>```json\n{"clips": [{"start": 39.0, "end": 70.0, "title": "Big moment", '
               '"description": "d", "hashtags": ["podcast"], "score": 90, "reason": "r"}]}\n```')
    calls = []

    class FakeCompletions:
        def create(self, **kw):
            calls.append(kw)
            if kw["response_format"]["type"] == "json_schema":
                raise openai.BadRequestError("no json_schema", response=_httpx_response(400), body=None)
            msg = types.SimpleNamespace(content=content, refusal=None)
            return types.SimpleNamespace(choices=[types.SimpleNamespace(message=msg, finish_reason="stop")])

    class FakeClient:
        def __init__(self, **kw):
            self.chat = types.SimpleNamespace(completions=FakeCompletions())

    monkeypatch.setattr(openai, "OpenAI", FakeClient)
    segments, excite = _talk(120, exciting_at=40)
    opt = Options(num_clips=1, ai="on", llm="ollama:llama3.2", min_seconds=20, max_seconds=40)
    clips, _ = highlights.pick_clips(segments, excite, 120, opt, "podcast")
    assert [c["response_format"]["type"] for c in calls] == ["json_schema", "json_object"]
    assert clips[0].picked_by == "ai" and clips[0].ai_model == "ollama:llama3.2"
    assert clips[0].title == "Big moment" and clips[0].hashtags == ["#podcast"]


def _httpx_response(status):
    import httpx2 as httpx

    return httpx.Response(status, request=httpx.Request("POST", "http://localhost/v1/chat/completions"))


def test_model_clip_is_fitted_to_length_limits():
    segments, _ = _talk(200, exciting_at=50)
    opt = Options(min_seconds=20, max_seconds=40)
    too_long = highlights.Clip(10.0, 150.0, 80)
    highlights._fit_duration(too_long, segments, 200, opt)
    assert 20 <= too_long.duration <= 40
    too_short = highlights.Clip(190.0, 195.0, 80)
    highlights._fit_duration(too_short, segments, 200, opt)
    assert too_short.end <= 200 and too_short.duration >= 19.9


def _edit(start=100, end=110, **kw):
    full = Rect(x=0, y=0, w=1, h=1)
    return EditDecision(start=start, end=end, main=Region(src=full, dst=full), **kw)


def test_captions_highlight_each_word_and_strip_markup():
    seg = _segment(100, "Hello {evil} world, this is great!")
    words = captions.edit_words([seg], _edit())
    assert [w.text for w in words] == ["Hello", "evil", "world", "this", "is", "great"]
    assert words[0].start == 0
    ass = captions.build_ass(words, 10, CaptionStyle(), TitleStyle(text="My {title}"))
    events = [line for line in ass.splitlines() if line.startswith("Dialogue: 0")]
    assert len(events) == len(words)
    assert "My title" in ass and "{evil}" not in ass and "HELLO" in ass
    assert all(line.count("&H00E5FF&") == 1 for line in events)  # #FFE500 in ASS byte order


def test_caption_style_is_applied():
    seg = _segment(0, "one two three four five six")
    style = CaptionStyle(color="#112233", highlight="#445566", max_words=2, uppercase=False, y=0.25, size=120)
    ass = captions.build_ass(captions.edit_words([seg], _edit(0, 10)), 10, style, TitleStyle(enabled=False))
    assert "Caption,Montserrat Black,120,&H00332211" in ass
    assert "\\pos(540,480)" in ass and "one" in ass and "ONE" not in ass
    first_group = [l for l in ass.splitlines() if l.startswith("Dialogue: 0")][0]
    assert first_group.endswith("{\\c&H665544&}one{\\c&H332211&} two")


def test_captions_censor_profanity():
    assert captions.censor_word("fuck") == "f***"
    assert captions.censor_word("Shit") == "S***"
    assert captions.censor_word("motherfucking") == "m************"
    assert captions.censor_word("bullshit") == "b*******"
    for clean in ("class", "assume", "Dickens", "cockpit", "hello", "shift"):
        assert captions.censor_word(clean) == clean
    words = captions.edit_words([_segment(0, "what the fuck is this shit")], _edit(0, 10))
    ass = captions.build_ass(words, 10, CaptionStyle(), TitleStyle(enabled=False))
    assert "F***" in ass and "S***" in ass and "FUCK" not in ass and "SHIT" not in ass
    raw = captions.build_ass(words, 10, CaptionStyle(censor=False), TitleStyle(enabled=False))
    assert "FUCK" in raw


def test_cuts_remove_words_and_shift_later_ones():
    seg = _segment(0, "a b c d e f g h i j")  # word i starts at 0.4*i
    ed = _edit(0, 4, cuts=[(0.75, 1.55)])     # removes c (0.8) d (1.2)
    words = captions.edit_words([seg], ed)
    assert [w.text for w in words] == ["a", "b", "e", "f", "g", "h", "i", "j"]
    assert words[2].start == pytest.approx(1.6 - 0.8)
    assert ed.duration == pytest.approx(3.2)


def test_edit_ranges_merge_and_map_times():
    ed = _edit(10, 40, cuts=[(15, 20), (18, 22), (39, 50), (5, 6)])
    assert ed.cuts == [(15.0, 22.0), (39.0, 40.0)]
    ranges = kept_ranges(ed)
    assert ranges == [(10.0, 15.0), (22.0, 39.0)]
    assert source_to_output(25, ranges) == pytest.approx(8)
    assert source_to_output(16, ranges) is None


def test_edit_rejects_nonsense():
    with pytest.raises(ValueError):
        _edit(10, 10.5)
    with pytest.raises(ValueError):
        _edit(10, 20, cuts=[(10, 19.5)])
    with pytest.raises(ValueError):
        Rect(x=0, y=0, w=1.5, h=1)
    with pytest.raises(ValueError):
        CaptionStyle(color="red")


@pytest.mark.parametrize("layout", ["fill", "fit", "square", "facecam_top", "facecam_bottom", "facecam_pip"])
@pytest.mark.parametrize("size", [(1920, 1080), (1280, 720), (1080, 1920), (1366, 766)])
def test_presets_give_valid_crops(layout, size):
    sw, sh = size
    face = Rect(x=0.8, y=0.7, w=0.08, h=0.14)
    main, cam = layouts.preset(layout, sw / sh, 0.3, face, facecam.overlay_from_face(face))
    assert (cam is not None) == layout.startswith("facecam")
    for region in filter(None, (main, cam)):
        w, h, x, y = filtergraph.crop_box(region.src, region.dst, sw, sh)
        dw, dh, dx, dy = filtergraph.dst_box(region.dst)
        assert w % 2 == 0 and h % 2 == 0 and 0 <= x <= sw - w and 0 <= y <= sh - h
        assert abs(w / h - dw / dh) < 0.03  # no stretching
        assert dx + dw <= 1080 and dy + dh <= 1920


def test_filtergraph_with_cuts_and_facecam():
    main, cam = layouts.preset("facecam_top", 16 / 9)
    ed = EditDecision(start=10, end=30, cuts=[(12, 13), (20, 25)], layout="facecam_top", main=main, facecam=cam)
    g = filtergraph.build(ed, 1920, 1080, 30, True, "clip.ass")
    assert g.duration == pytest.approx(14)
    assert "concat=n=3:v=1:a=1" in g.filter and "trim=start=3.000:end=10.000" in g.filter
    assert "overlay=0:0" in g.filter and "ass=clip.ass" in g.filter  # facecam drawn over the game
    assert g.audio_label == "aout"
    g = filtergraph.build(_edit(0, 5), 1920, 1080, 120, False, None)
    assert "concat" not in g.filter and "fps=60" in g.filter and g.audio_label is None


def test_effects_in_filtergraph():
    ed = _edit(0, 12)
    g = filtergraph.build(ed, 1920, 1080, 30, True, "clip.ass")
    assert not any(f in g.filter for f in ("zoompan", "colorchannelmixer", "vignette", "fade=", "color=c="))
    ed.effects = Effects(look="bw", vignette=True, zoom="punch", fade=True, progress="top", progress_color="#ff0000")
    g = filtergraph.build(ed, 1920, 1080, 30, True, "clip.ass")
    f = g.filter
    # Effects come before the captions so the text is never zoomed, tinted or darkened.
    assert f.index("zoompan") < f.index("colorchannelmixer") < f.index("vignette") < f.index("ass=clip.ass")
    assert "color=c=#FF0000" in f and "overlay=x='-w+w*t/12.000':y=0" in f
    assert "fade=t=out:st=11.600" in f and "afade=t=out:st=11.600" in f
    assert set(filtergraph.LOOKS) == set(LOOKS) - {"none"}


def test_punch_zoom_toggles_at_cuts_and_in_long_stretches():
    assert filtergraph.punch_segments([3.0]) == []                       # short clip: no punch
    assert filtergraph.punch_segments([3.0, 3.0]) == [(3.0, 6.0)]        # zoom in after the cut
    assert filtergraph.punch_segments([12.0]) == [(4.0, 8.0)]            # every ~4 s otherwise


def test_render_with_cuts_has_expected_length(tmp_path):
    src = tmp_path / "src.mp4"
    media.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=8",
               "-f", "lavfi", "-i", "sine=f=440:d=8", "-pix_fmt", "yuv420p", *media.encoder().args, "-c:a", "aac", str(src)])
    info = media.probe(src)
    main, cam = layouts.preset("facecam_bottom", info.width / info.height)
    ed = EditDecision(start=1, end=7, cuts=[(2, 3), (4, 4.5)], layout="facecam_bottom", main=main, facecam=cam,
                      title=TitleStyle(text="Hello"),
                      effects=Effects(look="warm", vignette=True, zoom="slow", fade=True, progress="bottom"))
    out = tmp_path / "clip.mp4"
    render.render_edit(src, out, ed, info, [Word(0.2, 0.6, "hi")])
    got = media.probe(out)
    assert (got.width, got.height) == (1080, 1920) and got.has_audio
    assert got.duration == pytest.approx(4.5, abs=0.15)


def test_options_reject_inverted_range():
    with pytest.raises(ValueError):
        Options(min_seconds=50, max_seconds=30)


def test_ssl_works_on_worker_threads_after_import():
    """Model downloads and Claude calls run on the web app's worker thread."""
    import subprocess
    import sys

    code = ("import clipper, ssl, threading\n"
            "ok = []\n"
            "t = threading.Thread(target=lambda: ok.append(ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)))\n"
            "t.start(); t.join()\n"
            "assert ok\n")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
