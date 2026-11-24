"""Local web app: upload a video, edit the clips it finds, render and download them."""

from __future__ import annotations

import functools
import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from . import filtergraph, layouts, llm, pipeline
from .captions import censor_word, clean_word
from .facecam import FaceInfo
from .models import CaptionStyle, EditDecision, Effects, Options, TitleStyle

DATA = Path(os.environ.get("CLIPPER_DATA", "data")).resolve()
JOBS = DATA / "jobs"
UPLOADS = DATA / "uploads"
PRESETS = DATA / "presets.json"
STATIC = Path(__file__).parent / "static"
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".flv", ".ts"}
JOB_ID = re.compile(r"[0-9a-f]{32}")


@asynccontextmanager
async def _lifespan(_: FastAPI):
    _startup()
    yield


app = FastAPI(title="Clipper", lifespan=_lifespan)
app.mount("/static", StaticFiles(directory=STATIC), name="static")
_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_queue: "queue.Queue[tuple]" = queue.Queue()


# --------------------------------------------------------------------------- job state


def _save(job: dict) -> None:
    folder = JOBS / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "job.json.tmp"
    tmp.write_text(json.dumps(job, ensure_ascii=False))
    tmp.replace(folder / "job.json")


def _update(job_id: str, persist: bool = False, **changes) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return
        job.update(changes)
        if persist or "status" in changes:  # progress ticks are frequent; persist only state changes
            _save(job)


def _set_render(job_id: str, n: int, persist: bool = False, **changes) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return
        job.setdefault("renders", {}).setdefault(str(n), {}).update(changes)
        if persist:
            _save(job)


def _refresh_result(job_id: str) -> None:
    try:
        summary = pipeline.load_summary(JOBS / job_id)
    except (OSError, ValueError):
        return
    _update(job_id, persist=True, result=summary)


def _run_analyze(job_id: str, job: dict) -> None:
    _update(job_id, status="running", message="Starting", progress=0.0)
    try:
        summary = pipeline.process(
            Path(job["source_path"]), JOBS / job_id, Options(**job["options"]),
            lambda message, fraction: _update(job_id, message=message, progress=round(fraction, 3)),
        )
        _update(job_id, status="done", message="Done", progress=1.0, result=summary)
    except Exception as err:  # a failed job must never take the worker down
        traceback.print_exc()
        _update(job_id, status="failed", message=str(err) or err.__class__.__name__)


def _run_render(job_id: str, job: dict, n: int) -> None:
    _set_render(job_id, n, persist=True, status="running", progress=0.0, message="Rendering")
    try:
        pipeline.render_clip(Path(job["source_path"]), JOBS / job_id, n,
                             lambda f: _set_render(job_id, n, progress=round(f, 3)))
        _set_render(job_id, n, status="done", progress=1.0, message="")
    except Exception as err:
        traceback.print_exc()
        _set_render(job_id, n, status="failed", message=str(err) or err.__class__.__name__)
    _refresh_result(job_id)


def _worker() -> None:
    while True:
        task = _queue.get()
        with _lock:
            job = _jobs.get(task[1])
        if job is None:  # deleted while queued
            continue
        if task[0] == "analyze":
            _run_analyze(task[1], job)
        else:
            _run_render(task[1], job, task[2])


def _startup() -> None:
    JOBS.mkdir(parents=True, exist_ok=True)
    UPLOADS.mkdir(parents=True, exist_ok=True)
    for file in JOBS.glob("*/job.json"):
        try:
            job = json.loads(file.read_text())
        except ValueError:
            continue
        if job["status"] in ("queued", "running"):
            job.update(status="failed", message="Interrupted when the app was stopped.")
        for state in job.get("renders", {}).values():
            if state.get("status") in ("queued", "running"):
                state.update(status="failed", message="Interrupted when the app was stopped.")
        _jobs[job["id"]] = job
    threading.Thread(target=_worker, daemon=True).start()


def _public(job: dict) -> dict:
    return {k: v for k, v in job.items() if k not in ("source_path", "uploaded")}


def _job(job_id: str) -> dict:
    if not JOB_ID.fullmatch(job_id):
        raise HTTPException(404, "No such job.")
    with _lock:
        job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "No such job.")
    return job


def _clip(job: dict, n: int) -> dict:
    clips = (job.get("result") or {}).get("clips", [])
    entry = next((c for c in clips if c["n"] == n), None)
    if entry is None or not pipeline.edit_path(JOBS / job["id"], n).is_file():
        raise HTTPException(404, "No such clip.")
    return entry


def _busy(job: dict, n: int) -> bool:
    return job.get("renders", {}).get(str(n), {}).get("status") in ("queued", "running")


# --------------------------------------------------------------------------- pages and media


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


@app.get("/media/{job_id}/{filename}")
def media_file(job_id: str, filename: str, download: bool = False) -> FileResponse:
    if not JOB_ID.fullmatch(job_id) or not re.fullmatch(r"(clip_\d+\.(mp4|jpg)|proxy_\d+\.mp4)", filename):
        raise HTTPException(404)
    path = JOBS / job_id / filename
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, filename=filename if download else None,
                        headers={"Cache-Control": "no-cache"})


@functools.lru_cache(maxsize=1)
def _fonts() -> list[str]:
    try:
        out = subprocess.run(["fc-list", ":", "family"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ["Montserrat Black"]
    names = {name.strip() for line in out.splitlines() for name in line.split(",") if name.strip()}
    return sorted(names, key=str.lower)


@app.get("/api/fonts")
def fonts() -> list[str]:
    return _fonts()


@app.get("/api/llm")
def llm_info() -> dict:
    """The model used when a job does not name one, and the providers it may name."""
    try:
        default = llm.parse_spec().label
    except ValueError as err:  # a bad CLIPPER_LLM: show it rather than fail the page
        default = f"invalid CLIPPER_LLM ({err})"
    return {"default": default, "providers": list(llm.PROVIDERS)}


# --------------------------------------------------------------------------- jobs


@app.put("/api/upload")
async def upload(request: Request, name: str) -> dict:
    """Raw request body is the file; streamed to disk so multi-GB videos are fine."""
    safe = re.sub(r"[^\w.\- ]", "_", Path(name).name)[-120:] or "video.mp4"
    if Path(safe).suffix.lower() not in VIDEO_SUFFIXES:
        raise HTTPException(400, "That does not look like a video file.")
    upload_id = uuid.uuid4().hex
    target = UPLOADS / f"{upload_id}__{safe}"
    try:
        with target.open("wb") as fh:
            async for chunk in request.stream():
                fh.write(chunk)
    except BaseException:
        target.unlink(missing_ok=True)  # client went away mid-upload
        raise
    if target.stat().st_size == 0:
        target.unlink()
        raise HTTPException(400, "The upload was empty.")
    return {"upload_id": upload_id, "name": safe}


class JobRequest(BaseModel):
    upload_id: str | None = None
    path: str | None = None
    options: Options = Options()


@app.post("/api/jobs")
def create_job(body: JobRequest) -> dict:
    if body.upload_id:
        if not JOB_ID.fullmatch(body.upload_id):
            raise HTTPException(400, "Bad upload id.")
        matches = list(UPLOADS.glob(f"{body.upload_id}__*"))
        if not matches:
            raise HTTPException(404, "Upload not found.")
        source, uploaded = matches[0], True
        name = source.name.split("__", 1)[1]
    elif body.path:
        source, uploaded = Path(body.path.strip().strip('"')).expanduser(), False
        if not source.is_file():
            raise HTTPException(400, f"No file at {source}")
        name = source.name
    else:
        raise HTTPException(400, "Upload a video or give a file path.")

    job = {
        "id": uuid.uuid4().hex, "name": name, "created": time.time(),
        "status": "queued", "message": "Waiting", "progress": 0.0,
        "options": body.options.model_dump(), "result": None, "renders": {},
        # Uploaded sources are kept until the job is removed: every re-render needs them.
        "source_path": str(source), "uploaded": uploaded,
    }
    with _lock:
        _jobs[job["id"]] = job
        _save(job)
    _queue.put(("analyze", job["id"]))
    return _public(job)


@app.get("/api/jobs")
def list_jobs() -> list[dict]:
    with _lock:
        return [_public(j) for j in sorted(_jobs.values(), key=lambda j: j["created"], reverse=True)]


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    return _public(_job(job_id))


@app.post("/api/jobs/{job_id}/retry")
def retry_job(job_id: str) -> dict:
    """Run a failed analysis again with the same source and options."""
    job = _job(job_id)
    if job["status"] != "failed":
        raise HTTPException(409, "Only a failed job can be retried.")
    if not Path(job["source_path"]).is_file():
        raise HTTPException(410, "The source video is gone; add it again.")
    _update(job_id, status="queued", message="Waiting", progress=0.0)
    _queue.put(("analyze", job_id))
    return _public(job)


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    job = _job(job_id)
    with _lock:
        if job["status"] == "running" or any(
                r.get("status") in ("queued", "running") for r in job.get("renders", {}).values()):
            raise HTTPException(409, "This job is still working.")
        _jobs.pop(job_id, None)
    shutil.rmtree(JOBS / job_id, ignore_errors=True)
    if job.get("uploaded"):
        Path(job["source_path"]).unlink(missing_ok=True)
    return {"deleted": job_id}


# --------------------------------------------------------------------------- editor


@app.get("/api/jobs/{job_id}/clips/{n}/editor")
def editor_data(job_id: str, n: int) -> dict:
    """Everything the editor needs for one clip in one request."""
    job = _job(job_id)
    entry = _clip(job, n)
    folder = JOBS / job_id
    p_start, p_end = entry["proxy_start"], entry["proxy_end"]
    words = [[w.start, w.end, w.text] for s in pipeline.load_segments(folder)
             if s.end >= p_start and s.start <= p_end
             for w in s.words if p_start <= w.start < p_end and clean_word(w.text)]
    db = pipeline.load_loudness(folder)
    hop = 0.5
    envelope = [round(float(v), 1) for v in db[int(p_start / hop):int(p_end / hop) + 1]]
    summary = job["result"]
    return {
        "clip": entry,
        "edit": pipeline.load_edit(folder, n).model_dump(mode="json"),
        "words": [[round(a, 3), round(b, 3), clean_word(t), censor_word(clean_word(t))] for a, b, t in words],
        "envelope": {"hop": hop, "start": int(p_start / hop) * hop, "values": envelope},
        "source": {"width": summary["width"], "height": summary["height"], "duration": summary["duration"]},
        "faces": summary.get("faces"),
        "proxy": f"/media/{job_id}/{entry['proxy']}",
        "render": job.get("renders", {}).get(str(n)),
        "clip_count": len(summary["clips"]),
        "looks": filtergraph.LOOKS,
    }


@app.put("/api/jobs/{job_id}/clips/{n}/edit")
def save_edit(job_id: str, n: int, ed: EditDecision) -> dict:
    job = _job(job_id)
    entry = _clip(job, n)
    duration = job["result"]["duration"]
    if ed.end > duration + 0.5:
        raise HTTPException(400, "The clip ends after the video does.")
    pipeline.save_edit(JOBS / job_id, n, ed)
    with _lock:
        entry.update(edited_at=time.time(), duration=round(ed.duration, 2))
        _save(job)
    return ed.model_dump(mode="json")


@app.get("/api/jobs/{job_id}/clips/{n}/layout")
def layout_preset(job_id: str, n: int, layout: str) -> dict:
    """Regions for a preset layout, computed with this clip's face position."""
    job = _job(job_id)
    entry = _clip(job, n)
    summary = job["result"]
    faces = FaceInfo.from_dict(summary.get("faces") or {})
    try:
        main, cam = layouts.preset(layout, summary["width"] / summary["height"], entry.get("face_x"),
                                   faces.face, faces.overlay)
    except ValueError as err:
        raise HTTPException(400, str(err)) from err
    return {"main": main.model_dump(), "facecam": cam.model_dump() if cam else None}


@app.post("/api/jobs/{job_id}/clips/{n}/reset")
def reset_edit(job_id: str, n: int) -> dict:
    job = _job(job_id)
    _clip(job, n)
    ed = pipeline.load_edit(JOBS / job_id, n, auto=True)
    pipeline.save_edit(JOBS / job_id, n, ed)
    return ed.model_dump(mode="json")


def _queue_render(job: dict, n: int) -> None:
    if _busy(job, n):
        return
    _set_render(job["id"], n, persist=True, status="queued", progress=0.0, message="Waiting")
    _queue.put(("render", job["id"], n))


@app.post("/api/jobs/{job_id}/clips/{n}/render")
def render(job_id: str, n: int) -> dict:
    job = _job(job_id)
    _clip(job, n)
    _queue_render(job, n)
    return {"queued": n}


@app.post("/api/jobs/{job_id}/render")
def render_all(job_id: str) -> dict:
    job = _job(job_id)
    if job["status"] != "done":
        raise HTTPException(409, "The video is still being analysed.")
    numbers = [c["n"] for c in job["result"]["clips"]]
    for n in numbers:
        _queue_render(job, n)
    return {"queued": numbers}


class StyleCopy(BaseModel):
    source: int
    parts: list[Literal["captions", "title", "layout", "effects"]] = ["captions", "title", "layout", "effects"]


def _apply_style(target: EditDecision, style: dict, parts: list[str], regions_for) -> EditDecision:
    data = target.model_dump()
    if "captions" in parts and style.get("captions"):
        data["captions"] = CaptionStyle(**style["captions"]).model_dump()
    if "title" in parts and style.get("title"):
        title = TitleStyle(**{**style["title"], "text": target.title.text}).model_dump()
        data["title"] = title
    if "effects" in parts and style.get("effects"):
        data["effects"] = Effects(**style["effects"]).model_dump()
    if "layout" in parts and style.get("layout"):
        data["layout"] = style["layout"]
        data["background"] = style.get("background", data["background"])
        data["background_color"] = style.get("background_color", data["background_color"])
        if style["layout"] == "custom":
            data["main"], data["facecam"] = style["main"], style.get("facecam")
        else:
            data["main"], data["facecam"] = regions_for(style["layout"])
    return EditDecision(**data)


def _regions_for(job: dict, entry: dict):
    summary = job["result"]
    faces = FaceInfo.from_dict(summary.get("faces") or {})

    def compute(layout: str):
        main, cam = layouts.preset(layout, summary["width"] / summary["height"], entry.get("face_x"),
                                   faces.face, faces.overlay)
        return main.model_dump(), cam.model_dump() if cam else None
    return compute


def _style_of(ed: EditDecision) -> dict:
    return {
        "captions": ed.captions.model_dump(),
        "effects": ed.effects.model_dump(),
        "title": ed.title.model_dump(exclude={"text"}),
        "layout": ed.layout, "background": ed.background, "background_color": ed.background_color,
        "main": ed.main.model_dump(), "facecam": ed.facecam.model_dump() if ed.facecam else None,
    }


@app.post("/api/jobs/{job_id}/apply-style")
def apply_style(job_id: str, body: StyleCopy) -> dict:
    """Copy one clip's caption/title/layout/effects style to every other clip of the video."""
    job = _job(job_id)
    _clip(job, body.source)
    folder = JOBS / job_id
    style = _style_of(pipeline.load_edit(folder, body.source))
    changed = []
    for entry in job["result"]["clips"]:
        if entry["n"] == body.source:
            continue
        ed = _apply_style(pipeline.load_edit(folder, entry["n"]), style, body.parts, _regions_for(job, entry))
        pipeline.save_edit(folder, entry["n"], ed)
        entry["edited_at"] = time.time()
        changed.append(entry["n"])
    return {"changed": changed}


# --------------------------------------------------------------------------- saved styles


class Preset(BaseModel):
    name: str = Field(min_length=1, max_length=60)
    style: dict


def _load_presets() -> list[dict]:
    try:
        return json.loads(PRESETS.read_text())
    except (OSError, ValueError):
        return []


@app.get("/api/presets")
def list_presets() -> list[dict]:
    return _load_presets()


@app.post("/api/presets")
def save_preset(body: Preset) -> list[dict]:
    try:  # validate the parts a preset carries
        CaptionStyle(**body.style.get("captions", {}))
        TitleStyle(**body.style.get("title", {}))
        Effects(**body.style.get("effects", {}))
    except ValidationError as err:
        raise HTTPException(400, "Invalid style.") from err
    presets = [p for p in _load_presets() if p["name"] != body.name] + [body.model_dump()]
    DATA.mkdir(parents=True, exist_ok=True)
    tmp = PRESETS.with_suffix(".tmp")
    tmp.write_text(json.dumps(presets, indent=2, ensure_ascii=False))
    tmp.replace(PRESETS)
    return presets


@app.delete("/api/presets/{name}")
def delete_preset(name: str) -> list[dict]:
    presets = [p for p in _load_presets() if p["name"] != name]
    PRESETS.write_text(json.dumps(presets, indent=2, ensure_ascii=False))
    return presets


@app.post("/api/jobs/{job_id}/clips/{n}/apply-preset")
def apply_preset(job_id: str, n: int, body: Preset) -> dict:
    """Apply a saved style to one clip (layout regions are recomputed for this clip)."""
    job = _job(job_id)
    entry = _clip(job, n)
    folder = JOBS / job_id
    try:
        ed = _apply_style(pipeline.load_edit(folder, n), body.style, ["captions", "title", "layout", "effects"],
                          _regions_for(job, entry))
    except (ValidationError, KeyError, ValueError) as err:
        raise HTTPException(400, "This preset does not fit this clip.") from err
    pipeline.save_edit(folder, n, ed)
    return ed.model_dump(mode="json")
