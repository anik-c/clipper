"""Video in, editable clips out.

    analyze()      slow, once per video: transcript, moments, facecam, default edits, proxies
    render_clip()  one clip from its saved EditDecision (re-run after every edit)
    process()      analyze + render everything, the one-shot path used by the CLI

Job folder layout:
    clips.json              summary the web app and CLI read
    edits/clip_NN.json      current EditDecision; clip_NN.auto.json is the analysis default
    proxy_NN.mp4            low-res editing copy of the clip's neighbourhood
    clip_NN.mp4 / .jpg      rendered clip and thumbnail
    .work/                  caches: transcript, loudness, faces
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import captions, facecam, highlights, layouts, media, proxy, render, signals
from .models import Clip, EditDecision, Options, Segment, TitleStyle
from .transcribe import transcribe

Progress = Callable[[str, float], None]  # (what is happening, overall 0..1)


# --------------------------------------------------------------------------- storage


def _write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def load_summary(out_dir: Path) -> dict:
    return json.loads((Path(out_dir) / "clips.json").read_text())


def save_summary(out_dir: Path, summary: dict) -> None:
    _write_json(Path(out_dir) / "clips.json", summary)


def edit_path(out_dir: Path, n: int, auto: bool = False) -> Path:
    return Path(out_dir) / "edits" / f"clip_{n:02d}{'.auto' if auto else ''}.json"


def load_edit(out_dir: Path, n: int, auto: bool = False) -> EditDecision:
    return EditDecision.model_validate_json(edit_path(out_dir, n, auto).read_text())


def save_edit(out_dir: Path, n: int, ed: EditDecision, auto: bool = False) -> None:
    path = edit_path(out_dir, n, auto)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_json(path, ed.model_dump(mode="json"))


def load_segments(out_dir: Path) -> list[Segment]:
    cache = Path(out_dir) / ".work" / "transcript.json"
    if not cache.is_file():
        return []
    return [Segment.from_dict(s) for s in json.loads(cache.read_text())["segments"]]


def load_loudness(out_dir: Path) -> np.ndarray:
    path = Path(out_dir) / ".work" / "loudness.npy"
    return np.load(path) if path.is_file() else np.zeros(0, dtype=np.float32)


def load_faces(out_dir: Path) -> facecam.FaceInfo:
    path = Path(out_dir) / ".work" / "faces.json"
    return facecam.FaceInfo.from_dict(json.loads(path.read_text())) if path.is_file() else facecam.FaceInfo()


# --------------------------------------------------------------------------- analysis


def _source_key(video: Path, **extra) -> dict:
    stat = video.stat()
    return {"size": stat.st_size, "mtime": int(stat.st_mtime), **extra}


def _load_or_transcribe(video: Path, work: Path, pcm, db, opt: Options, report) -> list[Segment]:
    """Transcription is the slow step, so cache it per source file + model."""
    key = _source_key(video, model=opt.whisper_model, language=opt.language)
    cache = work / "transcript.json"
    if cache.is_file():
        try:
            saved = json.loads(cache.read_text())
            if saved.get("key") == key:
                return [Segment.from_dict(s) for s in saved["segments"]]
        except (ValueError, KeyError):
            pass
    segments, _ = transcribe(pcm, db, opt.whisper_model, opt.language, report)
    _write_json(cache, {"key": key, "segments": [s.to_dict() for s in segments]})
    return segments


def _load_or_detect_faces(video: Path, work: Path, info: media.MediaInfo) -> facecam.FaceInfo:
    key = _source_key(video, v=1)
    cache = work / "faces.json"
    if cache.is_file():
        try:
            saved = json.loads(cache.read_text())
            if saved.get("key") == key:
                return facecam.FaceInfo.from_dict(saved["faces"])
        except (ValueError, KeyError):
            pass
    faces = facecam.detect(video, info)
    _write_json(cache, {"key": key, "faces": faces.to_dict()})
    return faces


def default_edit(clip: Clip, layout: str, info: media.MediaInfo, face_x: float | None,
                 faces: facecam.FaceInfo, opt: Options) -> EditDecision:
    main, cam = layouts.preset(layout, info.width / info.height, face_x, faces.face, faces.overlay)
    ed = EditDecision(start=clip.start, end=clip.end, layout=layout, main=main, facecam=cam,
                      title=TitleStyle(text=clip.title,
                                       seconds=4.0 if layout in ("fill", "facecam_pip") else None))
    ed.captions.enabled = opt.captions
    # Stacked layouts: the seam between face and game is the natural caption spot.
    if layout == "facecam_top":
        ed.captions.y = layouts.FACE_SHARE + 0.06
    elif layout == "facecam_bottom":
        ed.captions.y = 1 - layouts.FACE_SHARE - 0.06
    return ed


def analyze(video: Path, out_dir: Path, opt: Options, progress: Progress = lambda m, f: None,
            span: float = 1.0) -> dict:
    """Everything up to (not including) the final renders. `span` scales the progress range."""
    video, out_dir = Path(video), Path(out_dir)
    work = out_dir / ".work"
    work.mkdir(parents=True, exist_ok=True)
    say = lambda message, f: progress(message, f * span)  # noqa: E731

    say("Reading video", 0.0)
    info = media.probe(video)
    if not info.has_video:
        raise media.MediaError("This file has no video track.")

    segments: list[Segment] = []
    excite = np.zeros(0, dtype=np.float32)
    if info.has_audio:
        say("Extracting audio", 0.02)
        pcm_path = work / "audio.pcm"
        media.extract_pcm(video, pcm_path)
        pcm = signals.open_pcm(pcm_path)
        db = signals.loudness_db(pcm)
        np.save(work / "loudness.npy", db.astype(np.float32))
        excite = signals.excitement(db)
        segments = _load_or_transcribe(video, work, pcm, db, opt,
                                       lambda f: say("Transcribing speech", 0.05 + 0.6 * f))
        del pcm
        pcm_path.unlink(missing_ok=True)

    content_type = opt.content_type
    if content_type == "auto":
        content_type = highlights.detect_content_type(segments, info.duration)

    say("Finding the best moments", 0.66)
    clips, note = highlights.pick_clips(segments, excite, info.duration, opt, content_type)
    if not clips:
        clips = [Clip(0.0, min(info.duration, opt.max_seconds), 50.0, title=video.stem)]

    say("Looking for the streamer's face", 0.7)
    faces = _load_or_detect_faces(video, work, info)

    results = []
    for i, clip in enumerate(clips, 1):
        say(f"Preparing clip {i} of {len(clips)} for editing", 0.74 + 0.26 * (i - 1) / len(clips))
        face_x = render.find_face_x(video, clip.start, clip.duration, info)
        layout = render.default_layout(opt.layout, info, face_x, faces, content_type)
        ed = default_edit(clip, layout, info, face_x, faces, opt)
        save_edit(out_dir, i, ed, auto=True)
        save_edit(out_dir, i, ed)
        p_start, p_end = proxy.window(clip.start, clip.end, info)
        proxy.make(video, out_dir / f"proxy_{i:02d}.mp4", p_start, p_end, info)
        results.append({
            "n": i,
            "file": f"clip_{i:02d}.mp4",
            "thumbnail": f"clip_{i:02d}.jpg",
            "proxy": f"proxy_{i:02d}.mp4",
            "proxy_start": round(p_start, 3),
            "proxy_end": round(p_end, 3),
            "start": round(ed.start, 2),
            "end": round(ed.end, 2),
            "duration": round(ed.duration, 2),
            "score": clip.score,
            "title": clip.title,
            "description": clip.description,
            "hashtags": clip.hashtags,
            "reason": clip.reason,
            "picked_by": clip.picked_by,
            "ai_model": clip.ai_model,
            "layout": layout,
            "face_x": face_x,
            "edited_at": time.time(),
            "rendered_at": None,
        })

    summary = {
        "source": video.name,
        "source_path": str(video.resolve()),
        "duration": round(info.duration, 2),
        "width": info.width,
        "height": info.height,
        "content_type": content_type,
        "faces": faces.to_dict(),
        "note": note,
        "clips": results,
    }
    save_summary(out_dir, summary)
    say("Ready to edit", 1.0)
    return summary


# --------------------------------------------------------------------------- rendering


def render_clip(video: Path, out_dir: Path, n: int, progress: Callable[[float], None] = lambda f: None,
                summary: dict | None = None) -> dict:
    """Render clip `n` from its saved edit and update clips.json. Returns the clip entry."""
    video, out_dir = Path(video), Path(out_dir)
    info = media.probe(video)
    ed = load_edit(out_dir, n)
    words = captions.edit_words(load_segments(out_dir), ed) if ed.captions.enabled else []
    name = f"clip_{n:02d}"
    render.render_edit(video, out_dir / f"{name}.mp4", ed, info, words, progress)
    render.render_thumbnail(out_dir / f"{name}.mp4", out_dir / f"{name}.jpg", min(1.0, ed.duration / 2))

    summary = summary or load_summary(out_dir)
    entry = next(c for c in summary["clips"] if c["n"] == n)
    entry.update(start=round(ed.start, 2), end=round(ed.end, 2), duration=round(ed.duration, 2),
                 layout=ed.layout, rendered_at=time.time())
    if ed.title.text.strip():
        entry["title"] = ed.title.text.strip()
    save_summary(out_dir, summary)
    return entry


def process(video: Path, out_dir: Path, opt: Options, progress: Progress = lambda m, f: None) -> dict:
    span = 0.55 if opt.auto_render else 1.0
    summary = analyze(video, out_dir, opt, progress, span)
    if not opt.auto_render:
        return summary
    clips = summary["clips"]
    for i, clip in enumerate(clips):
        base = span + (1 - span) * i / len(clips)
        progress(f"Rendering clip {i + 1} of {len(clips)}", base)
        render_clip(video, out_dir, clip["n"],
                    lambda f, base=base: progress(f"Rendering clip {i + 1} of {len(clips)}",
                                                  base + (1 - span) * f / len(clips)),
                    summary)
    progress("Done", 1.0)
    return summary
