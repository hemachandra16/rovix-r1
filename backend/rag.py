"""
backend/rag.py
Reusable RAG module for the Rovix web backend.

Extracted from rag_cli.py — loads FAISS index, embedding model, and
CrossEncoder reranker ONCE at import time. Exposes:

  retrieve_and_build_context(query) -> (context_str, metadata_list, best_score) | None
  classify_domain(query)            -> str | None

No CLI dependencies. No LLM code. Just search + context building.
"""

import os
import json
import logging

# NOTE: numpy, faiss, and sentence_transformers are imported LAZILY
# inside _load_rag() to avoid blocking server startup.

logger = logging.getLogger("rovix.rag")

# ================================================================== #
#  PATHS & CONFIG
# ================================================================== #

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
VECTOR_DIR   = os.path.join(PROJECT_ROOT, "vector_store")

EMBED_MODEL  = "BAAI/bge-base-en-v1.5"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

RETRIEVE_K = 10          # FAISS candidates before reranking
TOP_K      = 5           # Final chunks after reranking
MIN_RERANK_SCORE = -2.0  # Skip RAG if best rerank score below this

# ================================================================== #
#  CATEGORY ROUTING (copied from rag_cli.py, kept in sync)
# ================================================================== #

CATEGORY_ROUTES = {
    "robotics": [
        "kinematics", "dynamics", "inverse kinematics", "forward kinematics",
        "jacobian", "dh parameter", "denavit", "trajectory", "manipulator",
        "end effector", "workspace", "singularity", "dof", "degrees of freedom",
        "homogeneous", "rotation matrix", "quaternion", "euler", "lagrangian",
        "newton-euler", "impedance control", "force control", "motion planning",
        "path planning", "velocity", "acceleration", "joint space", "task space",
        "ros", "ros2", "gazebo", "rviz", "urdf", "xacro", "launch file",
        "isaac", "isaac sim", "moveit", "nav2", "slam", "lidar",
        "odometry", "localization", "navigation", "costmap", "planner",
        "topic", "subscriber", "publisher", "node", "colcon", "ament",
        "tf", "transform", "frame",
    ],
    "robot_datasheets": [
        "payload", "reach", "repeatability", "torque sensor", "specification",
        "datasheet", "spec sheet", "ur5", "ur10", "ur3", "ur16", "ur20", "ur30",
        "universal robots", "kuka", "iiwa", "lbr",
        "franka", "panda", "emika", "research 3",
        "spot", "boston dynamics", "anymal", "anybotics",
        "unitree", "go1", "go2", "quadruped", "legged robot",
        "collaborative robot", "cobot", "industrial arm",
        "weight", "mounting", "ip rating", "communication protocol",
        "max speed", "joint range", "working range",
    ],
    "electronics": [
        "8051", "transistor", "resistor", "capacitor", "inductor",
        "op amp", "operational amplifier", "amplifier", "diode", "mosfet",
        "bjt", "voltage regulator", "power supply", "rectifier",
        "analog", "digital circuit", "logic gate", "flip flop",
        "pcb", "schematic", "breadboard", "oscilloscope", "multimeter",
        "drv8825", "drv8833", "l298", "h-bridge", "motor driver",
        "stepper", "stepper motor", "dc motor", "brushless",
        "electronics", "circuit", "ohm", "kirchhoff",
        "art of electronics", "horowitz",
    ],
    "embedded_systems": [
        "stm32", "stm32f1", "stm32f4", "cortex-m", "cortex m0", "cortex m3", "cortex m4",
        "esp32", "esp-idf", "esp idf", "espressif",
        "arduino", "atmega", "avr",
        "raspberry pi", "rp2040", "pico", "bcm2835",
        "microcontroller", "mcu", "embedded", "firmware",
        "gpio", "uart", "spi", "i2c", "pwm", "adc", "dac",
        "interrupt", "timer", "watchdog", "dma", "register",
        "rtos", "freertos", "hal", "peripheral",
        "flash", "eeprom", "bootloader", "linker", "startup",
    ],
    "control_systems": [
        "pid", "proportional", "integral", "derivative",
        "transfer function", "bode plot", "root locus", "nyquist",
        "state space", "controllability", "observability",
        "stability", "pole", "zero", "feedback",
        "compensator", "lead", "lag", "controller design",
        "step response", "impulse response", "frequency response",
        "laplace", "z-transform", "ogata", "astrom",
        "sliding mode", "adaptive control", "robust control",
        "lyapunov", "optimal control", "lqr", "mpc",
    ],
    "mechanical_design": [
        "shigley", "stress", "strain", "fatigue", "bearing",
        "gear", "shaft", "bolt", "weld", "spring",
        "material", "steel", "aluminum", "composite",
        "fea", "finite element", "structural", "deflection",
        "tolerance", "fit", "coupling", "mechanism",
        "callister", "materials science", "hardness", "tensile",
        "yield strength", "young modulus", "elasticity",
    ],
    "ros_simulation": [
        "simulink", "matlab", "simscape", "stateflow",
        "simulation", "model", "block diagram",
        "gazebo plugin", "sdf", "world file",
    ],
}


# ================================================================== #
#  MODULE-LEVEL LOADING (runs once on import)
# ================================================================== #

def _load_rag():
    """Load all RAG resources. Returns False if vector store not found."""
    global _index, _all_embeddings, _chunk_texts, _chunk_metadata
    global _category_indices, _embed_model, _reranker, _rag_ready

    # Lazy imports — only loaded when RAG is actually needed
    import numpy as np
    import faiss
    from sentence_transformers import SentenceTransformer, CrossEncoder

    index_path   = os.path.join(VECTOR_DIR, "faiss.index")
    embed_path   = os.path.join(VECTOR_DIR, "embeddings.npy")
    texts_path   = os.path.join(VECTOR_DIR, "chunk_texts.json")
    meta_path    = os.path.join(VECTOR_DIR, "chunk_metadata.json")

    if not all(os.path.exists(p) for p in [index_path, embed_path, texts_path, meta_path]):
        logger.warning("Vector store files not found — RAG disabled")
        _rag_ready = False
        return False

    logger.info("Loading FAISS index...")
    _index = faiss.read_index(index_path)
    logger.info(f"  FAISS: {_index.ntotal} vectors, {_index.d} dims")

    logger.info("Loading embeddings...")
    _all_embeddings = np.load(embed_path)

    logger.info("Loading chunk texts + metadata...")
    with open(texts_path, "r", encoding="utf-8") as f:
        _chunk_texts = json.load(f)
    with open(meta_path, "r", encoding="utf-8") as f:
        _chunk_metadata = json.load(f)

    # Build per-category index lookup
    _category_indices = {}
    for idx, meta in enumerate(_chunk_metadata):
        cat = meta.get("category", "other")
        _category_indices.setdefault(cat, []).append(idx)

    logger.info("  Categories: " + ", ".join(
        f"{cat}({len(ids)})" for cat, ids in sorted(_category_indices.items(), key=lambda x: -len(x[1]))
    ))

    logger.info(f"Loading embedding model: {EMBED_MODEL} (CPU)")
    _embed_model = SentenceTransformer(EMBED_MODEL, device="cpu")

    logger.info(f"Loading reranker: {RERANK_MODEL} (CPU)")
    _reranker = CrossEncoder(RERANK_MODEL, device="cpu")

    _rag_ready = True
    logger.info("RAG module ready ✓")
    return True


# Module-level state (populated lazily by _ensure_loaded)
_index = None
_all_embeddings = None
_chunk_texts = None
_chunk_metadata = None
_category_indices = {}
_embed_model = None
_reranker = None
_rag_ready = False
_rag_load_attempted = False


def _ensure_loaded():
    """Lazy-load RAG resources on first use (not at import time)."""
    global _rag_load_attempted
    if _rag_load_attempted:
        return _rag_ready
    _rag_load_attempted = True
    logger.info("[RAG] First query — loading RAG resources now (one-time, ~20-40s)...")
    import sys; sys.stdout.flush()
    return _load_rag()


# ================================================================== #
#  PUBLIC API
# ================================================================== #

def is_rag_ready() -> bool:
    """Check if RAG resources loaded successfully."""
    return _rag_ready


def classify_domain(query: str) -> str | None:
    """
    Classify query into a RAG domain category.
    Returns the best-matching category name, or None.
    """
    lower = query.lower()
    scores = {}
    for category, keywords in CATEGORY_ROUTES.items():
        score = sum(1 for kw in keywords if kw in lower)
        if score > 0:
            scores[category] = score
    if not scores:
        return None
    return max(scores, key=scores.get)


def retrieve_chunks(query: str, domain_cat: str | None = None,
                    top_k: int = TOP_K, retrieve_k: int = RETRIEVE_K) -> list[dict]:
    """
    Search FAISS for relevant chunks, then rerank with CrossEncoder.

    Returns a list of dicts: [{rank, score, faiss_score, text, metadata}, ...]
    """
    if not _ensure_loaded():
        return []

    import numpy as np
    import faiss

    # Embed query
    query_vec = _embed_model.encode([query], normalize_embeddings=True)
    query_vec = np.array(query_vec, dtype=np.float32)

    candidates = []

    # Category-filtered search
    if domain_cat and domain_cat in _category_indices:
        filtered = _category_indices[domain_cat]
        if len(filtered) >= retrieve_k:
            temp_index = faiss.IndexFlatIP(_index.d)
            temp_index.add(_all_embeddings[filtered])
            scores, local_ids = temp_index.search(query_vec, retrieve_k)
            for score, lid in zip(scores[0], local_ids[0]):
                gid = filtered[lid]
                candidates.append({
                    "faiss_score": float(score),
                    "text": _chunk_texts[gid],
                    "metadata": _chunk_metadata[gid],
                })
        else:
            domain_cat = None  # fall through to global

    # Global search fallback
    if not candidates:
        scores, idxs = _index.search(query_vec, retrieve_k)
        for score, idx in zip(scores[0], idxs[0]):
            if idx < len(_chunk_texts):
                candidates.append({
                    "faiss_score": float(score),
                    "text": _chunk_texts[idx],
                    "metadata": _chunk_metadata[idx],
                })

    # CrossEncoder reranking
    if candidates and len(candidates) > top_k:
        pairs = [(query, c["text"][:1000]) for c in candidates]
        ce_scores = _reranker.predict(pairs)
        for i, c in enumerate(candidates):
            c["rerank_score"] = float(ce_scores[i])
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        candidates = candidates[:top_k]

    results = []
    for rank, c in enumerate(candidates, 1):
        results.append({
            "rank": rank,
            "score": c.get("rerank_score", c["faiss_score"]),
            "faiss_score": c["faiss_score"],
            "text": c["text"],
            "metadata": c["metadata"],
        })
    return results


def build_context(results: list[dict], max_chars_per_chunk: int = 1500) -> str:
    """
    Build a context string from retrieved chunks for injection into an LLM prompt.
    """
    if not results:
        return ""

    blocks = []
    for r in results:
        meta = r["metadata"]
        source = meta.get("source_file", "unknown")
        category = meta.get("category", "")
        text = r["text"][:max_chars_per_chunk]
        blocks.append(f"[Source: {source} | Category: {category}]\n{text}")

    return "\n\n---\n\n".join(blocks)


def retrieve_and_build_context(query: str) -> tuple[str, list[dict], float] | None:
    """
    High-level API: classify domain → retrieve → rerank → build context.

    Returns:
        (context_str, results, best_score) if RAG finds relevant content above threshold
        None if RAG is disabled, no results, or scores are too low
    """
    if not _ensure_loaded():
        logger.debug("[RAG] not ready — skipping")
        return None

    domain = classify_domain(query)
    logger.info(f"[RAG] domain={domain}")

    results = retrieve_chunks(query, domain_cat=domain)

    if not results:
        logger.info("[RAG] no results found")
        return None

    best_score = max(r["score"] for r in results)
    logger.info(f"[RAG] {len(results)} results, best_score={best_score:.4f}")

    if best_score < MIN_RERANK_SCORE:
        logger.info(f"[RAG] best_score {best_score:.4f} < threshold {MIN_RERANK_SCORE} — skipping")
        return None

    context = build_context(results)
    return context, results, best_score
