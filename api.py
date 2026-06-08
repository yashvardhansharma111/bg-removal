"""FastAPI server: POST an image, get a transparent-PNG cutout back.

Run with::

    uvicorn api:app --host 0.0.0.0 --port 8000

Environment variables
---------------------
BG_MODEL_ID    HuggingFace model repo (default: ZhengPeng7/BiRefNet-portrait)
BG_DEVICE      cuda | cpu | cuda:0   (default: auto)
BG_IMAGE_SIZE  square inference resolution (default: 1024)
BG_MAX_BYTES   max upload size in bytes (default: 15728640 = 15 MiB)
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

import anyio
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

from inference import BackgroundRemover, DEFAULT_MODEL_ID, load_image_bytes

log = logging.getLogger("bg-remove.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

_remover: BackgroundRemover | None = None


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        log.warning("invalid %s; using default %d", name, default)
        return default


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _remover
    model_id  = os.environ.get("BG_MODEL_ID", DEFAULT_MODEL_ID)
    device    = os.environ.get("BG_DEVICE")
    image_size = _env_int("BG_IMAGE_SIZE", 1024)

    log.info("loading %s  (device=%s  image_size=%d)", model_id, device or "auto", image_size)
    _remover = BackgroundRemover(model_id=model_id, device=device, image_size=image_size)
    log.info("model ready — accepting requests")
    yield
    _remover = None


app = FastAPI(
    title="Background Removal API",
    description="BiRefNet-powered background removal for clothing & person images.",
    version="2.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok", "model_loaded": _remover is not None}


@app.post(
    "/remove-bg/",
    responses={200: {"content": {"image/png": {}}}},
    response_class=Response,
)
async def remove_bg(
    file: UploadFile = File(..., description="Image to process (jpg / png / webp)"),
    threshold: float = Query(0.5, ge=0.0, le=1.0, description="Foreground probability cutoff"),
    feather: int    = Query(3,   ge=0,   le=20,  description="Edge feathering radius in px"),
) -> Response:
    if _remover is None:
        raise HTTPException(status_code=503, detail="model not initialized")

    max_bytes = _env_int("BG_MAX_BYTES", 15 * 1024 * 1024)
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty upload")
    if len(data) > max_bytes:
        raise HTTPException(status_code=413, detail=f"upload exceeds {max_bytes} bytes")

    try:
        image_rgb = load_image_bytes(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    try:
        png_bytes = await anyio.to_thread.run_sync(
            lambda: _remover.remove_background_png(image_rgb, threshold=threshold, feather=feather)
        )
    except Exception:
        log.exception("inference failed for %s", file.filename)
        raise HTTPException(status_code=500, detail="inference failed")

    headers = {"Content-Disposition": f'inline; filename="{file.filename or "cutout"}.png"'}
    return Response(content=png_bytes, media_type="image/png", headers=headers)
