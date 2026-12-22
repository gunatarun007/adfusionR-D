"""Loopback-only FastAPI server. Local jobs use isolated, single-use folders."""

import json
import shutil
import subprocess as sp
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

import cv2 as cv
import numpy as np
from fastapi import FastAPI, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .media import ALTO, HERE, MODEL, metadata

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
RUNS = HERE / ".runs"
RUNS.mkdir(exist_ok=True)
pool = ThreadPoolExecutor(max_workers=1)
jobs = {}
lock = Lock()
FILES = {
    "original": "motion_original",
    "result": "motion_adfusion_output",
    "tracking": "motion_tracking_preview",
    "mask": "motion_segmentation_preview",
}


@app.middleware("http")
async def local(request: Request, call_next):
    origin = request.headers.get("origin")
    if origin and origin != f"http://{request.headers.get('host')}":
        return JSONResponse({"detail": "Local access only"}, 403)
    return await call_next(request)


def find(key):
    if key not in jobs:
        raise HTTPException(404, "This test expired. Upload the clip again.")
    return jobs[key]


def worker(key):
    folder = RUNS / key
    job = jobs[key]
    job.update(
        state="running", started=time.monotonic(), stage="Starting the local engine"
    )
    try:
        with (
            (folder / "process.log").open("w") as log,
            sp.Popen(
                [sys.executable, "-u", "-m", "playground.worker", str(folder)],
                cwd=HERE.parent,
                stdout=sp.PIPE,
                stderr=log,
                text=True,
            ) as proc,
        ):
            last = {}
            for line in proc.stdout:
                if line.startswith("EVENT "):
                    record = json.loads(line[6:])
                    if "state" in record:
                        last = record
                    else:
                        job.update(record)
                else:
                    log.write(line)
            if proc.wait() or not last:
                raise RuntimeError("Worker failed")
        if (folder / "surface.json").exists():
            last["surface"] = json.loads((folder / "surface.json").read_text())
        if (folder / "geometry.json").exists():
            last["geometry"] = json.loads((folder / "geometry.json").read_text())
        if last.get("state") == "done" and last.get("method") in ("screen", "replace"):
            last["creative"] = json.loads((folder / "creative.json").read_text())
        job.update(last)
    except (OSError, RuntimeError, ValueError, sp.SubprocessError):
        job.update(
            state="failed",
            reason="The local engine could not finish. Check disk space, model files and stream integrity.",
            seconds=time.monotonic() - job["started"],
        )


@app.post("/api/clips")
def upload(video: UploadFile):
    if not (video.filename or "").lower().endswith(".mp4"):
        raise HTTPException(422, "Choose an MP4 video.")
    key = uuid.uuid4().hex
    folder = RUNS / key
    folder.mkdir()
    path = folder / "motion_original.mp4"
    try:
        with path.open("wb") as stream:
            shutil.copyfileobj(video.file, stream)
        meta = metadata(path, prepare_upload=True)
        (folder / "source.json").write_text(json.dumps(meta))
    except Exception as exc:
        shutil.rmtree(folder, ignore_errors=True)
        raise HTTPException(
            422,
            str(exc)
            if isinstance(exc, ValueError)
            else "Unable to store or inspect the video.",
        ) from exc
    jobs[key] = {"state": "ready", "key": key, "meta": meta}
    return jobs[key]


@app.post("/api/clips/{key}/generate")
def generate(
    key: str,
    art: UploadFile | None = None,
    mode: str = Form("wall"),
    variants: list[UploadFile] | None = None,
    ratio: str = Form(""),
):
    from adfusion.opportunities import MODES

    if mode not in MODES:
        raise HTTPException(422, "Unknown placement mode")
    with lock:
        job = find(key)
        if job["state"] != "ready":
            raise HTTPException(409, "This clip has already been submitted.")
        if not MODEL.exists():
            raise HTTPException(503, "Missing local PPHumanSeg model.")
        from adfusion.creative import parse_ratio

        try:
            parse_ratio(ratio)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        uploads = ([art] if art else []) + (variants or [])
        if len(uploads) > 6 or (variants and not art):
            raise HTTPException(422, "Select one to six artwork formats.")
        if (ratio or variants) and mode not in ("screen", "replace", "auto"):
            raise HTTPException(
                422, "Artwork formats and ratio overrides require a replacement mode."
            )
        images = []
        for item in uploads:
            blob = item.file.read(16 * 1024 * 1024 + 1)
            if len(blob) > 16 * 1024 * 1024:
                raise HTTPException(422, "Each image must be at most 16 MiB.")
            if not blob.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8")):
                raise HTTPException(422, "Artwork must be a PNG or JPEG.")
            img = cv.imdecode(np.frombuffer(blob, np.uint8), cv.IMREAD_UNCHANGED)
            if (
                img is None
                or img.dtype != np.uint8
                or (img.ndim == 3 and img.shape[2] == 4 and np.any(img[:, :, 3] != 255))
            ):
                raise HTTPException(
                    422,
                    "Use an opaque 8-bit PNG or JPEG. Transparent artwork is unsupported.",
                )
            if min(img.shape[:2]) < 2 or img.shape[0] * img.shape[1] > 12000000:
                raise HTTPException(
                    422, "Use artwork between 2 pixels per side and 12 megapixels."
                )
            images.append(img)
        for i, img in enumerate(images):
            filename = "art.png" if i == 0 else f"format-{i - 1}.png"
            if not cv.imwrite(str(RUNS / key / filename), img):
                raise HTTPException(500, "Could not store artwork.")
        (RUNS / key / "formats.json").write_text(
            json.dumps({"extra": max(0, len(images) - 1), "ratio": ratio})
        )
        (RUNS / key / "mode.txt").write_text(mode)
        job.update(state="queued", stage="Waiting for the local engine")
        pool.submit(worker, key)
    return {"key": key}


@app.get("/api/clips/{key}")
def status(key: str):
    j = find(key).copy()
    if j["state"] == "running":
        j["seconds"] = time.monotonic() - j["started"]
    j.pop("started", None)
    return j


@app.delete("/api/clips/{key}")
def reset(key: str):
    with lock:
        job = find(key)
        if job["state"] in ("queued", "running"):
            raise HTTPException(409, "Processing is still active.")
        folder = RUNS / key
        if folder.resolve().parent != RUNS.resolve() or folder.is_symlink():
            raise HTTPException(400)
        shutil.rmtree(folder)
        del jobs[key]
    return {"removed": True}


@app.get("/api/alto")
def art_default():
    return FileResponse(ALTO)


@app.get("/api/media/{key}/{kind}")
def media(key: str, kind: str, download: bool = False):
    job = find(key)
    if kind in {"depth", "planes", "orientation", "grid", "quad"} and job.get(
        "geometry"
    ):
        return FileResponse(RUNS / key / (kind + ".jpg"), media_type="image/jpeg")
    if kind == "adapted" and job.get("creative"):
        return FileResponse(RUNS / key / "adapted.png", media_type="image/png")
    if kind == "surface" and job.get("surface"):
        return FileResponse(RUNS / key / "surface.png", media_type="image/png")
    if kind not in FILES or (kind != "original" and job["state"] != "done"):
        raise HTTPException(404)
    return FileResponse(
        RUNS / key / (FILES[kind] + ".mp4"),
        media_type="video/mp4",
        filename=f"AdFusion-{key[:8]}.mp4" if download else None,
    )


app.mount(
    "/", StaticFiles(directory=HERE / "dist", html=True, check_dir=False), name="ui"
)
