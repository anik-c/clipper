"""End-to-end: video in, vertical clips + metadata out."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np

from . import captions, highlights, media, render, signals
from .models import Clip, Options, Segment
from .transcribe import transcribe

Progress = Callable[[str, float], None]  # (what is happening, overall 0..1)


def _load_or_transcribe(video: Path, work: Path, pcm, db, opt: Options, report) -> list[Segment]:
    """Transcription is the slow step, so cache it per source file + model."""
    stat = video.stat()
    key = {"size": stat.st_size, "mtime": int(stat.st_mtime), "model": opt.whisper_model, "language": opt.language}
    cache = work / "transcript.json"
    if cache.is_file():
        try:
            saved = json.loads(cache.read_text())
            if saved.get("key") == key:
                return [Segment.from_dict(s) for s in saved["segments"]]
        except (ValueError, KeyError):
            pass
    segments, _ = transcribe(pcm, db, opt.whisper_model, opt.language, report)
    cache.write_text(json.dumps({"key": key, "segments": [s.to_dict() for s in segments]}))
    return segments


def process(video: Path, out_dir: Path, opt: Options, progress: Progress = lambda m, f: None) -> dict:
    video = Path(video)
    out_dir = Path(out_dir)
    work = out_dir / ".work"
    work.mkdir(parents=True, exist_ok=True)

    progress("Reading video", 0.0)
    info = media.probe(video)
    if not info.has_video:
        raise media.MediaError("This file has no video track.")

    segments: list[Segment] = []
    excite = np.zeros(0, dtype=np.float32)
    if info.has_audio:
        progress("Extracting audio", 0.02)
        pcm_path = work / "audio.pcm"
        media.extract_pcm(video, pcm_path)
        pcm = signals.open_pcm(pcm_path)
        db = signals.loudness_db(pcm)
        excite = signals.excitement(db)
        segments = _load_or_transcribe(
            video, work, pcm, db, opt,
            lambda f: progress("Transcribing speech", 0.05 + 0.45 * f),
        )
        del pcm
        pcm_path.unlink(missing_ok=True)

    content_type = opt.content_type
    if content_type == "auto":
        content_type = highlights.detect_content_type(segments, info.duration)

    progress("Finding the best moments", 0.52)
    clips, note = highlights.pick_clips(segments, excite, info.duration, opt, content_type)
    if not clips:
        clips = [Clip(0.0, min(info.duration, opt.max_seconds), 50.0, title=video.stem)]

    results = []
    for i, clip in enumerate(clips, 1):
        progress(f"Rendering clip {i} of {len(clips)}", 0.55 + 0.45 * (i - 1) / len(clips))
        face_x = None
        if opt.layout in ("auto", "fill", "square"):
            face_x = render.find_face_x(video, clip.start, clip.duration, info)
        layout = render.choose_layout(opt.layout, info, face_x)

        ass = None
        if opt.captions or clip.title:
            words = captions.clip_words(segments, clip.start, clip.end) if opt.captions else []
            # In a full-bleed crop a permanent headline covers the picture, so show it briefly.
            ass = captions.build_ass(words, clip.duration, clip.title,
                                     title_seconds=4.0 if layout == "fill" else None)

        name = f"clip_{i:02d}"
        out = out_dir / f"{name}.mp4"
        render.render_clip(video, out, clip.start, clip.duration, info, layout, face_x, ass)
        render.render_thumbnail(out, out_dir / f"{name}.jpg", min(1.0, clip.duration / 2))
        results.append({
            "file": out.name,
            "thumbnail": f"{name}.jpg",
            "start": round(clip.start, 2),
            "end": round(clip.end, 2),
            "duration": round(clip.duration, 2),
            "score": clip.score,
            "title": clip.title,
            "description": clip.description,
            "hashtags": clip.hashtags,
            "reason": clip.reason,
            "picked_by": clip.picked_by,
            "layout": layout,
        })

    summary = {
        "source": video.name,
        "duration": round(info.duration, 2),
        "content_type": content_type,
        "note": note,
        "clips": results,
    }
    (out_dir / "clips.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    progress("Done", 1.0)
    return summary
