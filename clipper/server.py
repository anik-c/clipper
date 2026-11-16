"""Local web app: upload a video, watch progress, preview and download the clips."""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .models import Options
from .pipeline import process

DATA = Path(os.environ.get("CLIPPER_DATA", "data")).resolve()
JOBS = DATA / "jobs"
UPLOADS = DATA / "uploads"
STATIC = Path(__file__).parent / "static"
VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".flv", ".ts"}



@asynccontextmanager
async def _lifespan(_: FastAPI):
    _startup()
    yield


app = FastAPI(title="Clipper", lifespan=_lifespan)
_jobs: dict[str, dict] = {}
_lock = threading.Lock()
_queue: "queue.Queue[str]" = queue.Queue()


def _save(job: dict) -> None:
    folder = JOBS / job["id"]
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "job.json.tmp"
    tmp.write_text(json.dumps(job, ensure_ascii=False))
    tmp.replace(folder / "job.json")


def _update(job_id: str, **changes) -> None:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return
        job.update(changes)
        if "status" in changes:  # progress ticks are frequent; persist only state changes
            _save(job)


def _worker() -> None:
    while True:
        job_id = _queue.get()
        with _lock:
            job = _jobs.get(job_id)
        if job is None:  # deleted while queued
            continue
        _update(job_id, status="running", message="Starting", progress=0.0)
        try:
            summary = process(
                Path(job["source_path"]), JOBS / job_id, Options(**job["options"]),
                lambda message, fraction: _update(job_id, message=message, progress=round(fraction, 3)),
            )
            _update(job_id, status="done", message="Done", progress=1.0, result=summary)
        except Exception as err:  # a failed job must never take the worker down
            _update(job_id, status="failed", message=str(err) or err.__class__.__name__)
        finally:
            if job.get("uploaded"):
                Path(job["source_path"]).unlink(missing_ok=True)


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
        _jobs[job["id"]] = job
    threading.Thread(target=_worker, daemon=True).start()


def _public(job: dict) -> dict:
    return {k: v for k, v in job.items() if k not in ("source_path", "uploaded")}


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC / "index.html")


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
        if not re.fullmatch(r"[0-9a-f]{32}", body.upload_id):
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
        "options": body.options.model_dump(), "result": None,
        "source_path": str(source), "uploaded": uploaded,
    }
    with _lock:
        _jobs[job["id"]] = job
        _save(job)
    _queue.put(job["id"])
    return _public(job)


@app.get("/api/jobs")
def list_jobs() -> list[dict]:
    with _lock:
        return [_public(j) for j in sorted(_jobs.values(), key=lambda j: j["created"], reverse=True)]


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str) -> dict:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            raise HTTPException(404, "No such job.")
        if job["status"] == "running":
            raise HTTPException(409, "This job is still running.")
        del _jobs[job_id]
    shutil.rmtree(JOBS / job_id, ignore_errors=True)
    if job.get("uploaded"):
        Path(job["source_path"]).unlink(missing_ok=True)
    return {"deleted": job_id}


@app.get("/media/{job_id}/{filename}")
def media_file(job_id: str, filename: str, download: bool = False) -> FileResponse:
    if not re.fullmatch(r"[0-9a-f]{32}", job_id) or not re.fullmatch(r"clip_\d+\.(mp4|jpg)", filename):
        raise HTTPException(404)
    path = JOBS / job_id / filename
    if not path.is_file():
        raise HTTPException(404)
    return FileResponse(path, filename=filename if download else None)
