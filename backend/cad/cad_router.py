"""
backend/cad/cad_router.py
FastAPI router for CAD generation and file download endpoints.
"""
import os
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel

logger = logging.getLogger("rovix.cad")

router = APIRouter(prefix="/api/cad", tags=["CAD"])

_CAD_OUTPUTS = Path(__file__).resolve().parent.parent / "cad_outputs"


class CADRequest(BaseModel):
    description: str


@router.post("/generate")
async def generate_cad(req: CADRequest):
    """Stream CAD generation as SSE events."""
    if not req.description.strip():
        raise HTTPException(status_code=422, detail="Description cannot be empty.")

    from backend.cad.cad_generator import generate_cad_stream

    logger.info(f"[/api/cad/generate] description={req.description[:80]!r}")

    return StreamingResponse(
        generate_cad_stream(req.description),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


_FORMAT_MAP = {
    "step": ("output.step", "application/step", "output.step"),
    "stl":  ("output.stl",  "application/sla",  "output.stl"),
    "urdf": ("output.urdf", "application/xml",   "output.urdf"),
}


@router.get("/download/{session_id}/{format}")
async def download_file(session_id: str, format: str):
    """Serve a generated CAD file for download."""
    if format not in _FORMAT_MAP:
        raise HTTPException(status_code=400, detail=f"Invalid format: {format}. Use step, stl, or urdf.")

    filename, media_type, download_name = _FORMAT_MAP[format]
    file_path = _CAD_OUTPUTS / session_id / filename

    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {format} for session {session_id}")

    logger.info(f"[/api/cad/download] session={session_id} format={format}")

    return FileResponse(
        path=str(file_path),
        media_type=media_type,
        filename=download_name,
    )
