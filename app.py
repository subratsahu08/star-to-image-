"""FastAPI backend serving the Starlight Sky web application and star transformation API."""

from __future__ import annotations

from contextlib import asynccontextmanager
import importlib.util
from pathlib import Path
import threading
import traceback

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from star_engine import generate_initial_sky, transform_image_to_stars, warm_background_remover

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Pre-warm the local background segmentation model only when PyTorch is installed."""
    if importlib.util.find_spec("torch") is not None:
        threading.Thread(target=warm_background_remover, daemon=True).start()
    yield


app = FastAPI(
    title="Celestial Star Weaver",
    description="Transforms uploaded images into dynamic constellations using sky stars.",
    version="1.0.0",
    lifespan=lifespan,
)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    """Serve the interactive night-sky web page."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
async def health() -> dict[str, str]:
    """Return service health status."""
    return {"status": "ok"}


@app.get("/api/sky")
async def get_initial_sky(
    star_count: int = Query(default=10000, ge=500, le=18000),
    seed: int | None = Query(default=None),
) -> dict:
    """Return initial star coordinates and moon configuration for the night sky."""
    return await run_in_threadpool(generate_initial_sky, star_count=star_count, seed=seed)


@app.post("/api/transform")
async def transform_image(
    file: UploadFile = File(...),
    star_count: int = Form(default=10000),
    detail_boost: float = Form(default=0.35),
    bg_fraction: float = Form(default=0.025),
    invert: bool = Form(default=False),
    focus_mode: str = Form(default="auto"),
    star_style: str = Form(default="auto"),
) -> dict:
    """Transform an uploaded image into a target constellation of `star_count` stars."""
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")

    image_bytes = await file.read()
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds the 20 MB size limit.")

    try:
        result = await run_in_threadpool(
            transform_image_to_stars,
            image_bytes=image_bytes,
            star_count=star_count,
            detail_boost=detail_boost,
            bg_fraction=bg_fraction,
            invert=invert,
            focus_mode=focus_mode,
            star_style=star_style,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(
            status_code=500,
            detail=f"Server processing error ({type(exc).__name__}): {exc}",
        ) from exc

    return result
