"""
FastAPI backend for Fundus AI — deployed on Hugging Face Spaces (Docker, port 7860).

Environment variables (set in HF Space secrets):
  HF_MODEL_REPO  — HF model repo containing best_model.pth
  HF_TOKEN       — read-access token for private repos
  MODEL_PATH     — optional override for local checkpoint path
  ALLOWED_ORIGIN — your Vercel frontend URL (e.g. https://fundus-ai.vercel.app)
"""

import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from .download_model import download_if_needed
from .inference import load_model, predict
from .config import cfg


ALLOWED_ORIGIN = os.getenv("ALLOWED_ORIGIN", "*")


@asynccontextmanager
async def lifespan(app: FastAPI):
    ckpt_path = download_if_needed()
    load_model(ckpt_path)
    yield


app = FastAPI(
    title="Fundus AI — Retinal Disease Classifier",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[ALLOWED_ORIGIN] if ALLOWED_ORIGIN != "*" else ["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# ── Routes ─────────────────────────────────────────────────────────────────────

@app.get("/health")
async def health():
    return {"status": "ok", "device": str(os.getenv("DEVICE", "cpu"))}


@app.get("/classes")
async def list_classes():
    return {"classes": list(cfg.classes)}


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    allowed = {"image/jpeg", "image/png", "image/bmp", "image/tiff", "image/webp"}
    if file.content_type not in allowed:
        raise HTTPException(415, f"Unsupported type '{file.content_type}'.")

    if file.size and file.size > 20 * 1024 * 1024:
        raise HTTPException(413, "File too large. Max 20 MB.")

    try:
        result = predict(await file.read())
    except ValueError as e:
        raise HTTPException(422, str(e))
    except RuntimeError as e:
        raise HTTPException(503, str(e))

    return JSONResponse(content=result)
