import logging
import sys
import os
import shutil

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ------------------------------------------------------------------ #
#  Logging — printed to terminal for debugging
# ------------------------------------------------------------------ #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(name)s  %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("rovix.api")

# ------------------------------------------------------------------ #
#  FastAPI app
# ------------------------------------------------------------------ #
app = FastAPI(title="Rovix API", version="1.0.0")

_cors_origins = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://localhost:5174")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in _cors_origins.split(",")],
    allow_methods=["POST", "GET", "OPTIONS"],
    allow_headers=["*"],
)

# ------------------------------------------------------------------ #
#  CAD Generator router
# ------------------------------------------------------------------ #
from backend.cad.cad_router import router as cad_router
app.include_router(cad_router)

# ------------------------------------------------------------------ #
#  ROS Workspace router
# ------------------------------------------------------------------ #
from backend.ros.ros_router import router as ros_router
app.include_router(ros_router)

# ------------------------------------------------------------------ #
#  Load AI pipeline at startup (model loads once)
# ------------------------------------------------------------------ #
import time as _time
_t0 = _time.time()

logger.info("Loading AI pipeline (DeepSeek LoRA)... RAG will load lazily on first robotics query.")
sys.stdout.flush()

_pipeline_error = "Pipeline not yet loaded"

try:
    from backend.pipeline import process_message
    elapsed = _time.time() - _t0
    logger.info(f"AI pipeline loaded in {elapsed:.1f}s ✓")
    logger.info("=" * 60)
    logger.info("  Rovix R1 backend is ready — send a message from the UI")
    logger.info("  (RAG will auto-load on first robotics theory question)")
    logger.info("=" * 60)
    PIPELINE_READY = True
except Exception as exc:
    logger.error(f"Pipeline import failed: {exc}", exc_info=True)
    PIPELINE_READY = False
    _pipeline_error = str(exc)

# ------------------------------------------------------------------ #
#  Request / Response models
# ------------------------------------------------------------------ #
class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    reply: str

# ------------------------------------------------------------------ #
#  /api/chat  endpoint
# ------------------------------------------------------------------ #
@app.post("/api/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    if not req.message.strip():
        raise HTTPException(status_code=422, detail="Message cannot be empty.")

    if not PIPELINE_READY:
        raise HTTPException(
            status_code=503,
            detail=f"AI pipeline not available: {_pipeline_error}"
        )

    logger.info(f"[/api/chat] message={req.message[:100]!r}")

    try:
        # process_message contains: routing → template / model call
        # It runs synchronously — model inference is CPU/GPU bound.
        # For true async non-blocking, use run_in_executor (see below).
        import asyncio
        loop = asyncio.get_event_loop()
        reply = await loop.run_in_executor(None, process_message, req.message)
    except Exception as exc:
        logger.error(f"Inference error: {exc}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Inference failed: {str(exc)}")

    logger.info(f"[/api/chat] reply={reply[:80]!r}")
    return ChatResponse(reply=reply)


# ------------------------------------------------------------------ #
#  Health check
# ------------------------------------------------------------------ #
@app.get("/health")
async def health():
    return {
        "status": "ok",
        "pipeline_ready": PIPELINE_READY,
    }
# ------------------------------------------------------------------ #
#  /api/upload  — receive a document file from the frontend
# ------------------------------------------------------------------ #
# Project-relative uploads folder — works on Linux containers and any cloud platform.
# Resolves to  <project_root>/uploads/  regardless of CWD.
_backend_dir = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.normpath(os.path.join(_backend_dir, "..", "uploads"))
os.makedirs(UPLOAD_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv"}

@app.post("/api/upload")
async def upload_document(file: UploadFile = File(...)):
    """
    Accept a document file (PDF / DOCX / TXT / MD / CSV) from the frontend.
    Saved to a project-relative 'uploads/' directory — cloud and container compatible.
    """
    filename = file.filename or "unnamed_file"
    ext = os.path.splitext(filename)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{ext}'. Allowed: PDF, DOCX, TXT, MD, CSV"
        )

    logger.info(f"[/api/upload] File received: {filename}")
    print(f"File received: {filename}")

    dest_path = os.path.join(UPLOAD_DIR, filename)
    try:
        with open(dest_path, "wb") as f:
            shutil.copyfileobj(file.file, f)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}")

    logger.info(f"[/api/upload] Saved to: {dest_path}")
    print(f"Saved to: uploads/{filename}")
    return {"path": dest_path, "filename": filename, "saved_to": f"uploads/{filename}"}
