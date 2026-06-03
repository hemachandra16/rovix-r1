"""
P1+P2: Re-extract text → Clean OCR → Re-chunk (500 tokens) → Re-embed (bge-base 768-dim) → Rebuild FAISS
"""
import os
import sys
import re
import json
import time
import numpy as np

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PDF_DIR = "RAG dataset"
TEXT_DIR = "processed_text"
CHUNK_DIR = "processed_chunks"
VECTOR_DIR = "vector_store"

for d in [TEXT_DIR, CHUNK_DIR, VECTOR_DIR]:
    os.makedirs(d, exist_ok=True)

# ============================================================
# STEP 1: RE-EXTRACT TEXT FROM PDFs (restore paragraph structure)
# ============================================================

def extract_text(pdf_path):
    """Extract text preserving paragraph structure."""
    try:
        import pdfplumber
        pages = []
        with pdfplumber.open(pdf_path) as pdf:
            for i, page in enumerate(pdf.pages, 1):
                text = page.extract_text()
                if text and text.strip():
                    pages.append(f"[PAGE {i}]\n{text}")
        return "\n\n".join(pages)
    except Exception:
        pass

    try:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        pages = []
        for i, page in enumerate(reader.pages, 1):
            text = page.extract_text()
            if text and text.strip():
                pages.append(f"[PAGE {i}]\n{text}")
        return "\n\n".join(pages)
    except Exception:
        return ""


def extract_all():
    print("=" * 60)
    print("STEP 1: RE-EXTRACTING TEXT FROM PDFs")
    print("=" * 60)

    pdfs = sorted([f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")])
    print(f"  Found {len(pdfs)} PDFs\n")

    for i, pdf_file in enumerate(pdfs, 1):
        pdf_path = os.path.join(PDF_DIR, pdf_file)
        txt_name = os.path.splitext(pdf_file)[0] + ".txt"
        txt_path = os.path.join(TEXT_DIR, txt_name)

        text = extract_text(pdf_path)

        if not text.strip():
            print(f"  [{i}/{len(pdfs)}] SKIP (no text): {pdf_file[:55]}")
            continue

        # Apply safe OCR cleanup (preserves paragraph breaks)
        text = clean_ocr_text(text)

        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(text)

        words = len(text.split())
        paras = text.count("\n\n")
        print(f"  [{i}/{len(pdfs)}] {pdf_file[:50]:50s} | {words:7,d} words | {paras:5d} paras")

    return len(pdfs)


# ============================================================
# SAFE OCR CLEANUP (preserves paragraph structure)
# ============================================================

def clean_ocr_text(text):
    """Fix OCR artifacts WITHOUT destroying paragraph breaks."""
    # Fix hyphenated line breaks: "charac-\n  terize" → "characterize"
    text = re.sub(r'(\w)-\s*\n\s*(\w)', r'\1\2', text)
    # Fix hyphenated words inline: "charac- terize" → "characterize"
    text = re.sub(r'(\w)- (\w)', r'\1\2', text)

    # Fix camelCase OCR: "Tofindthis" → "To find this" (lowercase→uppercase)
    text = re.sub(r'([a-z])([A-Z][a-z])', r'\1 \2', text)

    # Collapse 3+ spaces into 2 (but NOT newlines)
    text = re.sub(r' {3,}', '  ', text)

    # Collapse 4+ newlines into 2 (preserve paragraph breaks)
    text = re.sub(r'\n{4,}', '\n\n', text)

    # Remove lines that are ONLY page numbers / single digits
    lines = text.split('\n')
    cleaned = []
    for line in lines:
        s = line.strip()
        if s and re.match(r'^\d{1,3}$', s):
            continue  # skip standalone page numbers like "42"
        cleaned.append(line)
    text = '\n'.join(cleaned)

    return text


# ============================================================
# STEP 2: RE-CHUNK (target=500 tokens)
# ============================================================

CATEGORY_MAP = {
    "robotics": ["John Craig", "Bruno Siciliano", "Ashitava", "MR-largefont", "murray-li-sastry", "robot.pdf"],
    "control_systems": ["Modern Control Engineering", "Feedback Systems", "Ogata"],
    "mechanical_design": ["Shigley", "mechanical_engineering_design", "Callister"],
    "electronics": ["Paul Horowitz", "Art of Electronics", "8051", "intel_book", "DRV8825", "DRV8833", "L298"],
    "embedded_systems": [
        "stm32", "STM32", "cd00171190", "dm00031020", "pm0056", "pm0214", "pm0223",
        "esp32", "esp-idf", "kolban-ESP32", "RP-008371", "rp2040", "bcm2835",
        "RP-008348", "raspberry", "arduino", "Programming-Arduino",
    ],
    "robot_datasheets": [
        "UR10e", "UR5e", "ur10e", "ur5e", "710-965", "4rs0mqoa",
        "KUKA", "LBR", "Franka", "franka", "panda", "Spot", "spot",
        "ANYbotics", "anymal", "hutter2017", "Go1", "Go2", "Unitree", "unitree",
        "brochure-unitree", "11_2023_collective",
    ],
    "ros_simulation": [
        "ROS", "ros2", "Gentle Introduction to ROS", "gazebo", "Gazebo",
        "Simulink", "simulink", "MATLAB", "matlab", "slides_16", "IsaacSim",
    ],
}

DOC_TYPE_MAP = {
    "textbook": ["John Craig", "Bruno Siciliano", "Ashitava", "MR-largefont", "murray-li-sastry",
                 "Ogata", "Feedback Systems", "Shigley", "mechanical_engineering_design",
                 "Callister", "Paul Horowitz", "8051", "intel_book", "Programming-Arduino",
                 "kolban-ESP32", "Gentle Introduction to ROS", "robot.pdf"],
    "reference_manual": ["cd00171190", "dm00031020", "pm0056", "pm0214", "pm0223",
                         "esp32_technical_reference", "esp-idf", "rp2040", "bcm2835", "stm32.pdf"],
    "datasheet": ["DRV8825", "DRV8833", "L298", "KUKA", "LBR", "Franka", "franka", "panda",
                  "ur10e_e-series", "ur5e_e-series", "ANYbotics", "anymal-technical",
                  "Go1 Datasheet", "Unitree-Go2-EDU", "11_2023_collective", "RP-008348",
                  "spot-spec", "spot-cam", "spot-eap"],
    "user_manual": ["UR10e_User_Manual", "UR5e_User_Manual", "710-965",
                    "Go2-User-Manual", "Spot+IFU", "spot_arm_information"],
    "tutorial": ["ROS2-Robot-Programming", "ros2-tutorial", "ros2-industrial",
                 "ros2 lect", "ROS2_IsaacSim", "gazebo_tutorial",
                 "Simulink_Introduction", "matlab-expo", "slides_16",
                 "arduino_a_technical_reference"],
    "brochure": ["brochure-unitree"],
    "paper": ["hutter2017"],
}


def categorize_file(filename):
    for category, patterns in CATEGORY_MAP.items():
        for p in patterns:
            if p.lower() in filename.lower():
                return category
    return "other"


def get_doc_type(filename):
    for doc_type, patterns in DOC_TYPE_MAP.items():
        for p in patterns:
            if p.lower() in filename.lower():
                return doc_type
    return "other"


def chunk_text(text, source_file, category, doc_type,
               target_size=500, min_size=100, max_size=800, overlap_pct=0.12):
    """Split by paragraph, targeting ~500 words per chunk."""
    chunks = []
    # Split on double-newlines (paragraph boundaries)
    paragraphs = re.split(r'\n\s*\n', text)

    current_chunk = ""
    current_pages = set()
    chunk_idx = 0

    for para in paragraphs:
        para = para.strip()
        if not para:
            continue

        page_matches = re.findall(r'\[PAGE\s+(\d+)\]', para)
        for pm in page_matches:
            current_pages.add(int(pm))

        candidate = current_chunk + "\n\n" + para if current_chunk else para
        tokens = len(candidate.split())

        if tokens > max_size and current_chunk:
            # Flush current chunk
            chunk_idx += 1
            tc = len(current_chunk.split())
            page_list = sorted(current_pages) if current_pages else []
            chunks.append(_make_chunk(
                current_chunk, source_file, category, doc_type, chunk_idx, tc, page_list))

            # Overlap
            overlap_n = int(tc * overlap_pct)
            words = current_chunk.split()
            overlap = " ".join(words[-overlap_n:]) if overlap_n else ""
            current_chunk = overlap + "\n\n" + para if overlap else para
            last_p = page_list[-1] if page_list else None
            current_pages = {last_p} if last_p else set()
            for pm in page_matches:
                current_pages.add(int(pm))

        elif tokens >= target_size:
            # Reached target, flush
            chunk_idx += 1
            page_list = sorted(current_pages) if current_pages else []
            chunks.append(_make_chunk(
                candidate, source_file, category, doc_type, chunk_idx, tokens, page_list))

            overlap_n = int(tokens * overlap_pct)
            words = candidate.split()
            overlap = " ".join(words[-overlap_n:]) if overlap_n else ""
            current_chunk = overlap
            last_p = page_list[-1] if page_list else None
            current_pages = {last_p} if last_p else set()
        else:
            current_chunk = candidate

    # Handle remainder
    if current_chunk:
        tc = len(current_chunk.split())
        if tc >= min_size:
            chunk_idx += 1
            page_list = sorted(current_pages) if current_pages else []
            chunks.append(_make_chunk(
                current_chunk, source_file, category, doc_type, chunk_idx, tc, page_list))
        elif chunks:
            chunks[-1]["text"] += "\n\n" + current_chunk.strip()
            chunks[-1]["token_count"] = len(chunks[-1]["text"].split())

    return chunks


def _make_chunk(text, source_file, category, doc_type, idx, token_count, page_list):
    return {
        "chunk_id": f"{os.path.splitext(source_file)[0]}_chunk_{idx:04d}",
        "source_file": source_file,
        "category": category,
        "doc_type": doc_type,
        "chapter": "",
        "section": "",
        "page_range": [page_list[0], page_list[-1]] if page_list else [],
        "token_count": token_count,
        "has_code": bool(re.search(r'(def\s+\w+|#include|void\s+\w+|import\s+\w+)', text)),
        "has_tables": text.count("|") > 10,
        "text": text.strip(),
    }


def rechunk_all():
    print("\n" + "=" * 60)
    print("STEP 2: RE-CHUNKING (target=500, max=800)")
    print("=" * 60)

    txt_files = sorted([f for f in os.listdir(TEXT_DIR) if f.endswith(".txt")])
    all_chunks = []
    category_counts = {}

    for i, txt_file in enumerate(txt_files, 1):
        txt_path = os.path.join(TEXT_DIR, txt_file)
        pdf_name = os.path.splitext(txt_file)[0] + ".pdf"
        category = categorize_file(pdf_name)
        doc_type = get_doc_type(pdf_name)

        with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()

        if len(text.strip()) < 100:
            print(f"  [{i}/{len(txt_files)}] SKIP: {txt_file[:50]}")
            continue

        chunks = chunk_text(text, pdf_name, category, doc_type)

        jsonl_name = os.path.splitext(txt_file)[0] + ".jsonl"
        jsonl_path = os.path.join(CHUNK_DIR, jsonl_name)
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

        all_chunks.extend(chunks)
        category_counts[category] = category_counts.get(category, 0) + len(chunks)
        print(f"  [{i}/{len(txt_files)}] {pdf_name[:50]:50s} → {len(chunks):5d} chunks")

    avg = sum(c["token_count"] for c in all_chunks) / len(all_chunks) if all_chunks else 0
    print(f"\n  Total: {len(all_chunks)} chunks (avg {avg:.0f} tokens)")
    for cat, count in sorted(category_counts.items(), key=lambda x: -x[1]):
        print(f"    {cat:25s}: {count:6d}")

    return all_chunks


# ============================================================
# STEP 3: RE-EMBED (bge-base 768-dim)
# ============================================================

def reembed(all_chunks):
    print("\n" + "=" * 60)
    print("STEP 3: RE-EMBEDDING (BAAI/bge-base-en-v1.5, 768-dim)")
    print("=" * 60)

    from sentence_transformers import SentenceTransformer

    model_name = "BAAI/bge-base-en-v1.5"
    print(f"  Loading: {model_name}")
    model = SentenceTransformer(model_name)
    dim = model.get_sentence_embedding_dimension()
    print(f"  Dimension: {dim}")

    texts = [c["text"] for c in all_chunks]
    print(f"  Encoding {len(texts)} chunks...")

    start = time.time()
    embeddings = model.encode(texts, batch_size=32, show_progress_bar=True,
                              normalize_embeddings=True)
    elapsed = time.time() - start
    embeddings = np.array(embeddings, dtype=np.float32)
    print(f"  Done: {elapsed:.1f}s ({len(texts)/elapsed:.1f} chunks/sec)")
    print(f"  Shape: {embeddings.shape}")

    np.save(os.path.join(VECTOR_DIR, "embeddings.npy"), embeddings)

    metadata = [{k: v for k, v in c.items() if k != "text"} for c in all_chunks]
    with open(os.path.join(VECTOR_DIR, "chunk_metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=1)

    with open(os.path.join(VECTOR_DIR, "chunk_texts.json"), "w", encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False)

    mb = os.path.getsize(os.path.join(VECTOR_DIR, "embeddings.npy")) / 1024 / 1024
    print(f"  Saved: embeddings.npy ({mb:.1f} MB)")
    return embeddings, model_name


# ============================================================
# STEP 4: REBUILD FAISS
# ============================================================

def rebuild_faiss(embeddings):
    print("\n" + "=" * 60)
    print("STEP 4: REBUILDING FAISS INDEX")
    print("=" * 60)

    import faiss
    dim = embeddings.shape[1]
    print(f"  Vectors: {embeddings.shape[0]}, Dimensions: {dim}")

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"  Index built: {index.ntotal} vectors")

    path = os.path.join(VECTOR_DIR, "faiss.index")
    faiss.write_index(index, path)
    mb = os.path.getsize(path) / 1024 / 1024
    print(f"  Saved: {path} ({mb:.1f} MB)")
    return mb


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    t0 = time.time()
    extract_all()
    all_chunks = rechunk_all()
    embeddings, model_name = reembed(all_chunks)
    idx_mb = rebuild_faiss(embeddings)

    avg = sum(c["token_count"] for c in all_chunks) / len(all_chunks) if all_chunks else 0
    print(f"\n{'=' * 60}")
    print("PIPELINE COMPLETE")
    print(f"{'=' * 60}")
    print(f"  Chunks    : {len(all_chunks)} (avg {avg:.0f} tokens)")
    print(f"  Embeddings: {embeddings.shape}")
    print(f"  Model     : {model_name}")
    print(f"  FAISS     : {idx_mb:.1f} MB")
    print(f"  Time      : {(time.time() - t0) / 60:.1f} min")
