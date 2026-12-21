"""FastAPI app: serves the site (story, app, help) and the inference endpoints (journals 443, 445, 449).

    python -m server --repo "<main working tree>" --open   # opens http://127.0.0.1:8765/app (or the next free port)

Safety for a local app that a browser can reach from any website (audit of journal 447): requests must name this
computer as host and come from the app's own pages, bodies are refused by size before they are read, a series waits in
a short queue and can be cancelled, and the uploaded originals are deleted as soon as a job is done.
"""
from __future__ import annotations

import re
import shutil
import threading
import time
import traceback
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, File, Form, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from .inference import (ALTITUDE_RANGE_M, FOCAL_RANGE_PX, GSD_RANGE_M, MAX_PHOTOS, MIN_SCORE, PAIR_MODELS, SCORE_RANGE,
                        AppError, check_range)

SITE = Path(__file__).resolve().parents[1]
MAX_UPLOAD_BYTES = 400 * 1024 * 1024         # one orthophoto
MAX_PHOTO_BYTES = 100 * 1024 * 1024          # one drone photo
MAX_CAMERA_BYTES = 64 * 1024                 # camera.json
MAX_BODY_BYTES = {"/api/ortho": MAX_UPLOAD_BYTES + (1 << 20), "/api/series": MAX_PHOTOS * MAX_PHOTO_BYTES + (1 << 20)}
MAX_WAITING = 2                              # series jobs waiting behind the running one
LOCAL_HOSTS = ("127.0.0.1", "localhost")
JOB_FILE_RE = re.compile(r"^(preview(_[0-9]{1,2})?\.jpg|crowns\.csv|crowns\.geojson|trees\.csv|observations\.csv|pairs\.csv|result\.json)$")
JOB_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}([0-9a-f]{6})?$")   # 12 hex digits since journal 449, 6 before
FIELD_CODES = {"gsd_m": "gsd_invalid", "altitude_m": "altitude_invalid", "focal_px": "focal_invalid",
               "min_score": "score_invalid", "file": "file_missing", "photos": "file_missing"}


def _display_name(filename: str | None, k: int) -> str:
    """The user's file name without any folder, for ordering and showing (never used as a path)."""
    name = re.split(r"[\\/]", filename or "")[-1].strip()
    return (name or f"photo_{k + 1}")[:120]


def _save_upload(upload: UploadFile, dest: Path, max_bytes: int = MAX_UPLOAD_BYTES) -> Path:
    """Write an upload to ``dest`` (keeping only a safe suffix of the original name) with a size limit."""
    suffix = Path(upload.filename or "").suffix.lower()
    if not re.fullmatch(r"\.[a-z0-9]{1,5}", suffix or ".x"):
        suffix = ""
    path = dest.with_suffix(suffix) if suffix else dest
    n = 0
    with open(path, "wb") as f:
        while chunk := upload.file.read(1 << 20):
            n += len(chunk)
            if n > max_bytes:
                raise AppError("file_too_large", f"A file is larger than {max_bytes // (1 << 20) or 1} MB.", 413)
            f.write(chunk)
    if n == 0:
        raise AppError("empty_file", "The uploaded file is empty.")
    return path


def _remove_uploads(job_dir: Path) -> None:
    """Delete the uploaded originals of a finished job; previews and results stay for the 24 hours."""
    for p in job_dir.glob("*"):
        if p.is_file() and re.match(r"^(upload|photo_[0-9]{2}|camera)(\.[a-z0-9]{1,5})?$", p.name):
            p.unlink(missing_ok=True)


def create_app(engine, allowed_hosts=LOCAL_HOSTS + ("testserver",)) -> FastAPI:
    app = FastAPI(title="Two Views of a Tree", docs_url=None, redoc_url=None, openapi_url=None)
    app.state.engine = engine
    hosts = {h.lower() for h in allowed_hosts}

    @app.exception_handler(AppError)
    async def _app_error(_: Request, e: AppError):
        return JSONResponse({"error": e.code, "detail": e.detail}, status_code=e.status)

    @app.exception_handler(RequestValidationError)
    async def _bad_field(_: Request, e: RequestValidationError):
        fields = [str(err.get("loc", ["", ""])[-1]) for err in e.errors()]
        code = next((FIELD_CODES[f] for f in fields if f in FIELD_CODES), "generic")
        return JSONResponse({"error": code, "detail": "A field of the form is missing or not a number."}, status_code=422)

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, e: Exception):
        traceback.print_exception(e)  # the console of the server shows what happened; the page gets no internals
        return JSONResponse({"error": "generic", "detail": "Unexpected error on the server."}, status_code=500)

    @app.middleware("http")
    async def _guard(request: Request, call_next):
        """Host and Origin checks (DNS rebinding, other websites), body size before reading, cache revalidation."""
        host = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]").lower()
        if hosts and host not in hosts:
            return JSONResponse({"error": "forbidden", "detail": "Unknown host."}, status_code=403)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            origin = request.headers.get("origin")
            if origin and origin != "null" and urlsplit(origin).netloc.lower() != (request.headers.get("host") or "").lower():
                return JSONResponse({"error": "forbidden", "detail": "Requests must come from the app's own pages."}, status_code=403)
            limit = MAX_BODY_BYTES.get(request.url.path)
            length = request.headers.get("content-length")
            if limit and length and length.isdigit() and int(length) > limit:
                return JSONResponse({"error": "file_too_large", "detail": "The upload is too large."}, status_code=413)
        response = await call_next(request)
        if not request.url.path.startswith("/api/jobs/") or request.url.path.endswith("/status"):
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    @app.get("/api/health")
    def health():
        return engine.health()

    @app.post("/api/ortho")
    def ortho(file: UploadFile = File(...), gsd_m: float | None = Form(None), min_score: float = Form(MIN_SCORE)):
        check_range(gsd_m, *GSD_RANGE_M, "pixel_size_out_of_range", "The pixel size in metres")
        check_range(min_score, *SCORE_RANGE, "score_invalid", "The detection threshold")
        clean_old_jobs(engine.jobs_dir)
        job, job_dir = engine.new_job()
        try:
            path = _save_upload(file, job_dir / "upload")
            result = engine.run_ortho(path, job, job_dir, gsd_m=gsd_m, min_score=min_score)
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        _remove_uploads(job_dir)
        return result

    jobs: dict[str, dict] = {}  # series jobs of this server run: state, progress, created, cancel flag
    jobs_lock = threading.Lock()
    app.state.jobs = jobs

    def set_state(job: str, **state):
        with jobs_lock:
            old = jobs.get(job, {})
            jobs[job] = {"created": old.get("created", time.time()), "cancel": old.get("cancel", False), **state}

    @app.post("/api/series", status_code=202)
    def series(photos: list[UploadFile] = File(...), altitude_m: float | None = Form(None), focal_px: float | None = Form(None),
               camera: UploadFile | None = File(None), min_score: float = Form(MIN_SCORE), model: str | None = Form(None)):
        """A series of 2-20 photos runs in the background (minutes): the answer is the job; the page polls its status."""
        if not 2 <= len(photos) <= MAX_PHOTOS:
            raise AppError("photo_count", f"Upload 2 to {MAX_PHOTOS} photos of one flight.")
        check_range(altitude_m, *ALTITUDE_RANGE_M, "altitude_invalid", "The flight height in metres")
        check_range(focal_px, *FOCAL_RANGE_PX, "focal_invalid", "The focal length in pixels")
        check_range(min_score, *SCORE_RANGE, "score_invalid", "The detection threshold")
        model_key = model.strip().lower() if model else None
        if model_key is not None and model_key not in PAIR_MODELS:
            raise AppError("model_invalid", f"Unknown drone model: {model!r}.")
        with jobs_lock:
            waiting = sum(1 for s in jobs.values() if s["state"] in ("queued", "running"))
        if waiting > MAX_WAITING:
            raise AppError("busy", "The app is busy with other photo series; try again in a few minutes.", 429)
        clean_old_jobs(engine.jobs_dir)
        job, job_dir = engine.new_job()
        try:
            paths = [_save_upload(p, job_dir / f"photo_{k:02d}", MAX_PHOTO_BYTES) for k, p in enumerate(photos)]
            names = [_display_name(p.filename, k) for k, p in enumerate(photos)]
            cam = _save_upload(camera, job_dir / "camera", MAX_CAMERA_BYTES) if camera is not None and camera.filename else None
        except Exception:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        set_state(job, state="queued")

        def progress(**state):
            if jobs.get(job, {}).get("cancel"):
                raise AppError("cancelled", "The job was cancelled.")
            set_state(job, state="running", **state)

        def work():
            try:  # files first, state second: when the page sees the end, the uploads are already gone
                kwargs = {"altitude_m": altitude_m, "focal_px": focal_px, "camera": cam, "min_score": min_score, "progress": progress}
                if model_key is not None:
                    kwargs["model"] = model_key
                engine.run_series(paths, names, job, job_dir, **kwargs)
                _remove_uploads(job_dir)
                set_state(job, state="done")
            except AppError as e:
                shutil.rmtree(job_dir, ignore_errors=True)
                set_state(job, state="error", error=e.code, detail=e.detail)
            except Exception as e:  # noqa: BLE001 - reported to the page; the server keeps serving
                traceback.print_exception(e)
                shutil.rmtree(job_dir, ignore_errors=True)
                set_state(job, state="error", error="generic", detail="Unexpected error on the server.")

        threading.Thread(target=work, name=f"series-{job}", daemon=True).start()
        return {"job": job, "state": "queued"}

    @app.get("/api/jobs/{job}/status")
    def job_status(job: str):
        if JOB_RE.fullmatch(job):
            with jobs_lock:
                state = dict(jobs.get(job, {}))
            if state:
                state.pop("cancel", None)
                state.pop("created", None)
                return state
            if (engine.jobs_dir / job / "result.json").exists():
                return {"state": "done"}
        return JSONResponse({"error": "not_found", "detail": "No such job."}, status_code=404)

    @app.delete("/api/jobs/{job}")
    def cancel_job(job: str):
        """Cancel a queued or running series (checked between photos and pairs)."""
        with jobs_lock:
            state = jobs.get(job)
            if not JOB_RE.fullmatch(job) or state is None:
                return JSONResponse({"error": "not_found", "detail": "No such job."}, status_code=404)
            if state["state"] in ("queued", "running"):
                state["cancel"] = True
            if state["state"] == "queued":  # still waiting for the model: reported at once, the worker stops when its turn comes
                state.update(state="error", error="cancelled", detail="The job was cancelled.")
        return {"job": job, "cancel": True}

    @app.get("/api/jobs/{job}/{name}")
    def job_file(job: str, name: str):
        if not JOB_RE.fullmatch(job) or not JOB_FILE_RE.fullmatch(name):
            return JSONResponse({"error": "not_found", "detail": "No such file."}, status_code=404)
        path = engine.jobs_dir / job / name
        if not path.exists():
            return JSONResponse({"error": "not_found", "detail": "No such file."}, status_code=404)
        return FileResponse(path, filename=None if name.endswith(".jpg") else f"{job}-{name}")

    def page_endpoint(name: str):
        def endpoint():  # no parameters: nothing from the request reaches the file path
            return FileResponse(SITE / name)
        return endpoint

    for page, route in (("index.html", "/"), ("app.html", "/app"), ("help.html", "/help")):
        app.add_api_route(route, page_endpoint(page), methods=["GET"], include_in_schema=False)
    for folder in ("assets", "css", "js", "helpdata"):
        if (SITE / folder).exists():
            app.mount(f"/{folder}", StaticFiles(directory=SITE / folder), name=folder)
    return app


def clean_old_jobs(jobs_dir: Path, max_age_h: float = 24.0) -> int:
    """Remove job folders older than ``max_age_h`` hours (uploads are not kept longer)."""
    n = 0
    if not jobs_dir.exists():
        return 0
    for d in jobs_dir.iterdir():
        if d.is_dir() and JOB_RE.fullmatch(d.name) and time.time() - d.stat().st_mtime > max_age_h * 3600:
            shutil.rmtree(d, ignore_errors=True)
            n += 1
    return n


def prune_jobs(jobs: dict, max_age_h: float = 24.0) -> int:
    """Drop finished job entries older than ``max_age_h`` hours from the in-memory table."""
    old = [j for j, s in list(jobs.items()) if s.get("state") in ("done", "error") and time.time() - s.get("created", 0) > max_age_h * 3600]
    for j in old:
        jobs.pop(j, None)
    return len(old)
