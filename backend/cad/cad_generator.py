"""
backend/cad/cad_generator.py
Core CAD generation pipeline: Groq LLM → CadQuery execution → STEP/STL/URDF output.

CadQuery requires OCP which only has binary wheels for Python 3.9-3.12.
Since qlora_env uses Python 3.14, we run CadQuery code as a subprocess
using a separate cad_env (Python 3.11) virtual environment.
"""
import os
import re
import uuid
import json
import asyncio
import logging
import subprocess
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("rovix.cad")

# Directories
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent  # D:\Robotics GPT
_BACKEND_DIR = Path(__file__).resolve().parent.parent
_CAD_OUTPUTS = _BACKEND_DIR / "cad_outputs"
_CAD_OUTPUTS.mkdir(parents=True, exist_ok=True)

# cad_env Python executable (Python 3.11 with cadquery + trimesh)
_CAD_PYTHON = _PROJECT_ROOT / "cad_env" / "Scripts" / "python.exe"
if not _CAD_PYTHON.is_file():
    logger.warning(f"[CAD] cad_env Python not found at {_CAD_PYTHON} — CadQuery execution will fail")

# Load system prompt from CAD_SKILL.md
_SKILL_PATH = Path(__file__).resolve().parent / "CAD_SKILL.md"
_SYSTEM_PROMPT = _SKILL_PATH.read_text(encoding="utf-8")

# Groq config
_CAD_API_KEY = os.getenv("GROQ_cadgenerator_API_KEY") or os.getenv("GROQ_API_KEY")
if not _CAD_API_KEY:
    raise EnvironmentError("GROQ_cadgenerator_API_KEY (or GROQ_API_KEY) not found in .env")

_MODEL = "llama-3.3-70b-versatile"


def _sse(event_type: str, **kwargs) -> str:
    """Format a single SSE data line."""
    payload = {"type": event_type, **kwargs}
    return f"data: {json.dumps(payload)}\n\n"


def _execute_cadquery(code: str, session_dir: str) -> dict:
    """
    Execute CadQuery code via cad_env subprocess (Python 3.11).

    Writes the LLM-generated code to a temp .py file in the session directory,
    rewrites export paths, then runs it using cad_env's Python executable.
    This keeps OCP/CadQuery completely out of qlora_env (Python 3.14).

    Returns dict with 'success', 'error', and file existence flags.
    """
    abs_dir = os.path.abspath(session_dir)
    script_path = os.path.join(abs_dir, "_cad_script.py")

    # Rewrite export paths to absolute session directory paths
    step_path = os.path.join(abs_dir, "output.step").replace("\\", "/")
    stl_path = os.path.join(abs_dir, "output.stl").replace("\\", "/")

    modified = code
    # Double-quote variants
    modified = modified.replace('result.export("output.step")', f'result.export(r"{step_path}")')
    modified = modified.replace('result.export("output.stl")',  f'result.export(r"{stl_path}")')
    # Single-quote variants
    modified = modified.replace("result.export('output.step')", f'result.export(r"{step_path}")')
    modified = modified.replace("result.export('output.stl')",  f'result.export(r"{stl_path}")')

    # Write script to temp file
    with open(script_path, "w", encoding="utf-8") as f:
        f.write(modified)

    logger.info(f"[CAD] Running CadQuery subprocess in {abs_dir}")
    logger.info(f"[CAD] Using Python: {_CAD_PYTHON}")

    try:
        proc = subprocess.run(
            [str(_CAD_PYTHON), script_path],
            capture_output=True,
            text=True,
            timeout=120,  # 2 minute timeout for complex models
            cwd=abs_dir,
        )

        if proc.returncode != 0:
            error_msg = (
                proc.stderr.strip()
                or proc.stdout.strip()
                or f"Process exited with code {proc.returncode} — likely an OpenCASCADE topology crash "
                   f"(e.g. fillet on degenerate geometry, holes touching plate edges, or invalid solid). "
                   f"Check that hole positions do not reach the part boundary and fillets are applied last."
            )
            # Keep only last 500 chars of stderr to avoid huge tracebacks
            if len(error_msg) > 500:
                error_msg = "..." + error_msg[-500:]
            logger.error(f"[CAD] Subprocess failed (exit {proc.returncode}):\n{error_msg}")
            return {"success": False, "step": False, "stl": False, "error": error_msg}

        step_exists = os.path.isfile(os.path.join(abs_dir, "output.step"))
        stl_exists = os.path.isfile(os.path.join(abs_dir, "output.stl"))

        logger.info(f"[CAD] Execution done — STEP={step_exists}, STL={stl_exists}")
        if proc.stdout.strip():
            logger.info(f"[CAD] stdout: {proc.stdout.strip()[:200]}")

        return {"success": True, "step": step_exists, "stl": stl_exists, "error": None}

    except subprocess.TimeoutExpired:
        logger.error("[CAD] Subprocess timed out after 120s")
        return {"success": False, "step": False, "stl": False, "error": "CadQuery execution timed out (120s limit)"}
    except Exception as exc:
        logger.error(f"[CAD] Subprocess error: {exc}", exc_info=True)
        return {"success": False, "step": False, "stl": False, "error": str(exc)}


async def generate_cad_stream(description: str):
    """
    Async generator that yields SSE events for the CAD generation pipeline.

    Flow: session setup → Groq streaming → CadQuery exec → URDF gen → download links
    """
    from groq import Groq  # lazy import

    # 1. Create session
    session_id = str(uuid.uuid4())[:8]
    session_dir = str(_CAD_OUTPUTS / session_id)
    os.makedirs(session_dir, exist_ok=True)
    logger.info(f"[CAD] Session {session_id} — description: {description[:80]!r}")

    # 2. Stream from Groq
    client = Groq(api_key=_CAD_API_KEY)
    full_code = ""

    try:
        stream = client.chat.completions.create(
            model=_MODEL,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": description},
            ],
            stream=True,
            max_tokens=2048,
            temperature=0.3,
        )

        for chunk in stream:
            delta = chunk.choices[0].delta
            if delta and delta.content:
                token = delta.content
                full_code += token
                yield _sse("token", content=token)

    except Exception as exc:
        logger.error(f"[CAD] Groq streaming error: {exc}", exc_info=True)
        yield _sse("error", message=f"LLM generation failed: {exc}")
        return

    if not full_code.strip():
        yield _sse("error", message="LLM returned empty code")
        return

    yield _sse("code_complete")

    # --- Post-processing: fix common LLM output issues ---

    # Fix 1: Strip markdown code fences if LLM added them
    full_code = full_code.strip()
    if full_code.startswith("```"):
        lines = full_code.split("\n")
        lines = [l for l in lines if not l.strip().startswith("```")]
        full_code = "\n".join(lines).strip()
        logger.info("[CAD] Stripped markdown code fences from LLM output")

    # Fix 2: Replace .push() with .pushPoints() — .push() doesn't exist in CadQuery
    if ".push(" in full_code:
        full_code = re.sub(r'\.push\(', '.pushPoints(', full_code)
        logger.info("[CAD] Auto-replaced .push() with .pushPoints()")

    # 3. Execute CadQuery
    yield _sse("status", message="Executing CadQuery...")

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _execute_cadquery, full_code, session_dir)

    if not result["success"]:
        yield _sse("error", message=f"CadQuery execution failed: {result['error']}")
        return

    if not result["stl"]:
        yield _sse("error", message="CadQuery ran but no STL file was produced")
        return

    # 4. Generate URDF from STL
    yield _sse("status", message="Generating URDF...")

    stl_path = os.path.join(session_dir, "output.stl")
    urdf_path = os.path.join(session_dir, "output.urdf")

    try:
        urdf_gen_script = str(Path(__file__).resolve().parent / "urdf_generator.py")
        proc = subprocess.run(
            [str(_CAD_PYTHON), "-c",
             f"import sys; sys.path.insert(0, ''); "
             f"exec(open(r'{urdf_gen_script}', encoding='utf-8').read()); "
             f"generate_urdf(r'{stl_path}', r'{urdf_path}')"],
            capture_output=True, text=True, timeout=30, cwd=session_dir,
        )
        urdf_exists = proc.returncode == 0 and os.path.isfile(urdf_path)
        if not urdf_exists and proc.stderr:
            logger.warning(f"[CAD] URDF subprocess error: {proc.stderr.strip()[-300:]}")
    except Exception as exc:
        logger.warning(f"[CAD] URDF generation failed: {exc}")
        urdf_exists = False

    # 5. Send completion with download URLs
    downloads = {}
    if result["step"]:
        downloads["step"] = f"/api/cad/download/{session_id}/step"
    if result["stl"]:
        downloads["stl"] = f"/api/cad/download/{session_id}/stl"
    if urdf_exists:
        downloads["urdf"] = f"/api/cad/download/{session_id}/urdf"

    yield _sse("complete", downloads=downloads, session_id=session_id)
    logger.info(f"[CAD] Session {session_id} complete — files: {list(downloads.keys())}")
