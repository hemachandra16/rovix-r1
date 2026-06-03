"""
RAG Pipeline — Full Execution
Steps: Text Extraction → Chunking → Embeddings → FAISS Index
"""
import os
import sys
import json
import time
import re
import numpy as np

if sys.stdout.encoding != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

RAG_DIR = "RAG dataset"
TEXT_DIR = "processed_text"
CHUNK_DIR = "processed_chunks"
VECTOR_DIR = "vector_store"

os.makedirs(TEXT_DIR, exist_ok=True)
os.makedirs(CHUNK_DIR, exist_ok=True)
os.makedirs(VECTOR_DIR, exist_ok=True)

# ============================================================
# DOCUMENT CATEGORIZATION
# ============================================================

CATEGORY_MAP = {
    "robotics": [
        "Introduction to Robotics by John Craig",
        "Robotics Modelling- Planning and Control by Bruno Siciliano",
        "Ashitava-ghosal-Robotics",
        "MR-largefont-v2",
        "murray-li-sastry-94",
        "robot.pdf",
    ],
    "control_systems": [
        "Modern Control Engineering",
        "Feedback Systems An Introduction",
    ],
    "mechanical_design": [
        "Shigley", "mechanical_engineering_design", "Callister",
    ],
    "electronics": [
        "Paul Horowitz", "Art of Electronics", "8051", "intel_book",
        "DRV8825", "DRV8833", "L298",
    ],
    "embedded_systems": [
        "stm32", "STM32", "cd00171190", "dm00031020", "pm0056", "pm0214", "pm0223",
        "esp32", "esp-idf", "kolban-ESP32",
        "RP-008371", "rp2040", "bcm2835",
        "RP-008348", "raspberry",
        "arduino", "Programming-Arduino",
    ],
    "robot_datasheets": [
        "UR10e", "UR5e", "ur10e", "ur5e", "710-965",
        "4rs0mqoa",
        "KUKA", "LBR",
        "Franka", "franka", "panda",
        "Spot", "spot",
        "ANYbotics", "anymal", "hutter2017",
        "Go1", "Go2", "Unitree", "unitree", "brochure-unitree",
        "11_2023_collective",
    ],
    "ros_simulation": [
        "ROS", "ros2", "Gentle Introduction to ROS",
        "gazebo", "Gazebo",
        "Simulink", "simulink", "MATLAB", "matlab", "slides_16",
        "IsaacSim",
    ],
}

DOC_TYPE_MAP = {
    "textbook": [
        "John Craig", "Bruno Siciliano", "Ashitava", "MR-largefont",
        "murray-li-sastry", "Ogata", "Feedback Systems", "Shigley",
        "mechanical_engineering_design", "Callister", "Paul Horowitz",
        "8051", "intel_book", "Programming-Arduino", "kolban-ESP32",
        "Gentle Introduction to ROS", "robot.pdf",
    ],
    "reference_manual": [
        "cd00171190", "dm00031020", "pm0056", "pm0214", "pm0223",
        "esp32_technical_reference", "esp-idf", "rp2040",
        "bcm2835", "stm32.pdf",
    ],
    "datasheet": [
        "DRV8825", "DRV8833", "L298", "KUKA", "LBR",
        "Franka", "franka", "panda",
        "ur10e_e-series_datasheets", "ur5e_e-series_datasheets",
        "ANYbotics", "anymal-technical", "anymal-x-technical",
        "Go1 Datasheet", "Unitree-Go2-EDU", "11_2023_collective",
        "RP-008348", "spot-spec", "spot-cam", "spot-eap",
    ],
    "user_manual": [
        "UR10e_User_Manual", "UR5e_User_Manual", "710-965",
        "Go2-User-Manual", "Spot+IFU", "spot_arm_information",
    ],
    "tutorial": [
        "ROS2-Robot-Programming", "ros2-tutorial", "ros2-industrial",
        "ros2 lect", "ROS2_IsaacSim", "gazebo_tutorial",
        "Simulink_Introduction", "matlab-expo", "slides_16",
        "arduino_a_technical_reference",
    ],
    "brochure": [
        "brochure-unitree",
    ],
    "paper": [
        "hutter2017",
    ],
}


def categorize_file(filename):
    cat = "other"
    for category, patterns in CATEGORY_MAP.items():
        for p in patterns:
            if p.lower() in filename.lower():
                cat = category
                break
        if cat != "other":
            break
    return cat


def get_doc_type(filename):
    dtype = "other"
    for doc_type, patterns in DOC_TYPE_MAP.items():
        for p in patterns:
            if p.lower() in filename.lower():
                dtype = doc_type
                break
        if dtype != "other":
            break
    return dtype


# ============================================================
# STEP 1 — TEXT EXTRACTION
# ============================================================

def extract_text_from_pdfs():
    print("=" * 60)
    print("STEP 1 — TEXT EXTRACTION")
    print("=" * 60)

    import pdfplumber

    pdf_files = sorted([f for f in os.listdir(RAG_DIR) if f.lower().endswith(".pdf")])
    total = len(pdf_files)
    success = 0
    failed = []

    for i, pdf_file in enumerate(pdf_files, 1):
        txt_name = os.path.splitext(pdf_file)[0] + ".txt"
        txt_path = os.path.join(TEXT_DIR, txt_name)

        if os.path.exists(txt_path) and os.path.getsize(txt_path) > 100:
            print(f"  [{i}/{total}] SKIP (exists): {pdf_file[:60]}")
            success += 1
            continue

        pdf_path = os.path.join(RAG_DIR, pdf_file)
        print(f"  [{i}/{total}] Extracting: {pdf_file[:60]}...", end=" ", flush=True)

        try:
            text_parts = []
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, 1):
                    page_text = page.extract_text()
                    if page_text:
                        text_parts.append(f"[PAGE {page_num}]\n{page_text}")

                    tables = page.extract_tables()
                    if tables:
                        for table in tables:
                            table_text = "\n".join(
                                " | ".join(str(cell) if cell else "" for cell in row)
                                for row in table if row
                            )
                            if table_text.strip():
                                text_parts.append(f"[TABLE]\n{table_text}")

            full_text = "\n\n".join(text_parts)

            if len(full_text.strip()) < 50:
                from pypdf import PdfReader
                reader = PdfReader(pdf_path)
                fallback_parts = []
                for page_num, page in enumerate(reader.pages, 1):
                    pt = page.extract_text()
                    if pt:
                        fallback_parts.append(f"[PAGE {page_num}]\n{pt}")
                full_text = "\n\n".join(fallback_parts)
                print(f"(pypdf fallback) ", end="")

            with open(txt_path, "w", encoding="utf-8", errors="replace") as f:
                f.write(full_text)

            chars = len(full_text)
            print(f"OK ({chars:,} chars)")
            success += 1

        except Exception as e:
            print(f"FAILED: {str(e)[:80]}")
            failed.append((pdf_file, str(e)[:80]))

    print(f"\nStep 1 Complete: {success}/{total} PDFs extracted")
    if failed:
        print(f"  Failed: {len(failed)}")
        for f, e in failed:
            print(f"    - {f[:50]}: {e}")
    return success


# ============================================================
# STEP 2 — CHUNKING
# ============================================================

def estimate_tokens(text):
    return len(text.split())


def detect_has_code(text):
    code_patterns = [
        r'def\s+\w+\s*\(', r'class\s+\w+', r'import\s+\w+',
        r'#include', r'int\s+main', r'void\s+\w+',
        r'ros2\s+', r'colcon\s+', r'\$\s+\w+',
    ]
    return any(re.search(p, text) for p in code_patterns)


def detect_has_tables(text):
    return "[TABLE]" in text or text.count("|") > 10


def find_section_breaks(text):
    patterns = [
        r'\n(?:Chapter\s+\d+[:\.]?\s*[A-Z])',
        r'\n(?:\d+\.\d+[\.\s]+[A-Z])',
        r'\n(?:\d+\s+[A-Z][A-Za-z\s]+\n)',
        r'\n(?:Section\s+\d+)',
        r'\n\[PAGE\s+\d+\]',
    ]
    breaks = set()
    for pattern in patterns:
        for m in re.finditer(pattern, text):
            breaks.add(m.start())
    return sorted(breaks)


def chunk_text(text, source_file, category, doc_type,
               target_size=1000, min_size=200, max_size=1500, overlap_pct=0.12):
    chunks = []
    paragraphs = re.split(r'\n\s*\n', text)
    current_chunk = ""
    current_pages = set()
    chunk_idx = 0

    for para in paragraphs:
        page_match = re.search(r'\[PAGE\s+(\d+)\]', para)
        if page_match:
            current_pages.add(int(page_match.group(1)))

        candidate = current_chunk + "\n\n" + para if current_chunk else para
        tokens = estimate_tokens(candidate)

        if tokens > max_size and current_chunk:
            chunk_idx += 1
            page_list = sorted(current_pages) if current_pages else []
            chunks.append({
                "chunk_id": f"{os.path.splitext(source_file)[0]}_chunk_{chunk_idx:04d}",
                "source_file": source_file,
                "category": category,
                "doc_type": doc_type,
                "chapter": "",
                "section": "",
                "page_range": [page_list[0], page_list[-1]] if page_list else [],
                "token_count": estimate_tokens(current_chunk),
                "has_code": detect_has_code(current_chunk),
                "has_tables": detect_has_tables(current_chunk),
                "text": current_chunk.strip(),
            })

            overlap_size = int(estimate_tokens(current_chunk) * overlap_pct)
            words = current_chunk.split()
            overlap_text = " ".join(words[-overlap_size:]) if overlap_size > 0 else ""
            current_chunk = overlap_text + "\n\n" + para
            last_page = page_list[-1] if page_list else None
            current_pages = {last_page} if last_page else set()
            if page_match:
                current_pages.add(int(page_match.group(1)))

        elif tokens >= target_size:
            chunk_idx += 1
            page_list = sorted(current_pages) if current_pages else []
            chunks.append({
                "chunk_id": f"{os.path.splitext(source_file)[0]}_chunk_{chunk_idx:04d}",
                "source_file": source_file,
                "category": category,
                "doc_type": doc_type,
                "chapter": "",
                "section": "",
                "page_range": [page_list[0], page_list[-1]] if page_list else [],
                "token_count": tokens,
                "has_code": detect_has_code(candidate),
                "has_tables": detect_has_tables(candidate),
                "text": candidate.strip(),
            })

            overlap_size = int(tokens * overlap_pct)
            words = candidate.split()
            overlap_text = " ".join(words[-overlap_size:]) if overlap_size > 0 else ""
            current_chunk = overlap_text
            last_page = page_list[-1] if page_list else None
            current_pages = {last_page} if last_page else set()
        else:
            current_chunk = candidate

    if current_chunk and estimate_tokens(current_chunk) >= min_size:
        chunk_idx += 1
        page_list = sorted(current_pages) if current_pages else []
        chunks.append({
            "chunk_id": f"{os.path.splitext(source_file)[0]}_chunk_{chunk_idx:04d}",
            "source_file": source_file,
            "category": category,
            "doc_type": doc_type,
            "chapter": "",
            "section": "",
            "page_range": [page_list[0], page_list[-1]] if page_list else [],
            "token_count": estimate_tokens(current_chunk),
            "has_code": detect_has_code(current_chunk),
            "has_tables": detect_has_tables(current_chunk),
            "text": current_chunk.strip(),
        })
    elif current_chunk and chunks:
        chunks[-1]["text"] += "\n\n" + current_chunk.strip()
        chunks[-1]["token_count"] = estimate_tokens(chunks[-1]["text"])

    return chunks


def run_chunking():
    print("\n" + "=" * 60)
    print("STEP 2 — CHUNKING")
    print("=" * 60)

    txt_files = sorted([f for f in os.listdir(TEXT_DIR) if f.endswith(".txt")])
    total_chunks = 0
    category_counts = {}
    all_chunks = []

    for i, txt_file in enumerate(txt_files, 1):
        txt_path = os.path.join(TEXT_DIR, txt_file)
        pdf_name = os.path.splitext(txt_file)[0] + ".pdf"
        category = categorize_file(pdf_name)
        doc_type = get_doc_type(pdf_name)

        with open(txt_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()

        if len(text.strip()) < 100:
            print(f"  [{i}/{len(txt_files)}] SKIP (too short): {txt_file[:50]}")
            continue

        chunks = chunk_text(text, pdf_name, category, doc_type)

        jsonl_name = os.path.splitext(txt_file)[0] + ".jsonl"
        jsonl_path = os.path.join(CHUNK_DIR, jsonl_name)
        with open(jsonl_path, "w", encoding="utf-8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk, ensure_ascii=False) + "\n")

        total_chunks += len(chunks)
        category_counts[category] = category_counts.get(category, 0) + len(chunks)
        all_chunks.extend(chunks)

        print(f"  [{i}/{len(txt_files)}] {pdf_name[:50]:50s} → {len(chunks):4d} chunks [{category}/{doc_type}]")

    print(f"\nStep 2 Complete: {total_chunks} total chunks from {len(txt_files)} files")
    print("\nChunks per category:")
    for cat, count in sorted(category_counts.items(), key=lambda x: -x[1]):
        print(f"  {cat:25s}: {count:6d}")

    avg_tokens = sum(c["token_count"] for c in all_chunks) / len(all_chunks) if all_chunks else 0
    print(f"\nAverage tokens per chunk: {avg_tokens:.0f}")

    return all_chunks


# ============================================================
# STEP 3 — EMBEDDINGS
# ============================================================

def generate_embeddings(all_chunks):
    print("\n" + "=" * 60)
    print("STEP 3 — EMBEDDINGS")
    print("=" * 60)

    from sentence_transformers import SentenceTransformer

    model_name = "BAAI/bge-small-en-v1.5"
    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)
    print(f"  Model loaded. Dimension: {model.get_sentence_embedding_dimension()}")

    texts = [c["text"] for c in all_chunks]
    print(f"  Encoding {len(texts)} chunks...")

    batch_size = 64
    start = time.time()
    embeddings = model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                              normalize_embeddings=True)
    elapsed = time.time() - start

    embeddings = np.array(embeddings, dtype=np.float32)
    print(f"  Encoding complete: {elapsed:.1f}s ({len(texts)/elapsed:.1f} chunks/sec)")
    print(f"  Shape: {embeddings.shape}")

    emb_path = os.path.join(VECTOR_DIR, "embeddings.npy")
    np.save(emb_path, embeddings)
    print(f"  Saved: {emb_path} ({os.path.getsize(emb_path) / 1024 / 1024:.1f} MB)")

    metadata = []
    for c in all_chunks:
        meta = {k: v for k, v in c.items() if k != "text"}
        metadata.append(meta)

    meta_path = os.path.join(VECTOR_DIR, "chunk_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=1)
    print(f"  Saved: {meta_path}")

    texts_path = os.path.join(VECTOR_DIR, "chunk_texts.json")
    with open(texts_path, "w", encoding="utf-8") as f:
        json.dump(texts, f, ensure_ascii=False)
    print(f"  Saved: {texts_path}")

    return embeddings, model_name


# ============================================================
# STEP 4 — FAISS INDEX
# ============================================================

def build_faiss_index(embeddings):
    print("\n" + "=" * 60)
    print("STEP 4 — FAISS INDEX")
    print("=" * 60)

    import faiss

    dim = embeddings.shape[1]
    n = embeddings.shape[0]
    print(f"  Building FAISS index: {n} vectors, {dim} dimensions")

    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)
    print(f"  Index built. Total vectors: {index.ntotal}")

    index_path = os.path.join(VECTOR_DIR, "faiss.index")
    faiss.write_index(index, index_path)
    index_size = os.path.getsize(index_path)
    print(f"  Saved: {index_path} ({index_size / 1024 / 1024:.1f} MB)")

    return index, index_size


# ============================================================
# STEP 5 — FINAL REPORT
# ============================================================

def final_report(all_chunks, embeddings, model_name, index_size):
    print("\n" + "=" * 60)
    print("STEP 5 — FINAL REPORT")
    print("=" * 60)

    txt_files = [f for f in os.listdir(TEXT_DIR) if f.endswith(".txt")]
    chunk_files = [f for f in os.listdir(CHUNK_DIR) if f.endswith(".jsonl")]

    avg_tokens = sum(c["token_count"] for c in all_chunks) / len(all_chunks) if all_chunks else 0

    print(f"""
  Total PDFs processed:      {len(txt_files)}
  Total chunks generated:    {len(all_chunks)}
  Average tokens per chunk:  {avg_tokens:.0f}
  Total embeddings created:  {embeddings.shape[0]}
  Embedding dimension:       {embeddings.shape[1]}
  Embedding model:           {model_name}
  FAISS index size on disk:  {index_size / 1024 / 1024:.1f} MB

  Directory structure:
    processed_text/          → {len(txt_files)} .txt files
    processed_chunks/        → {len(chunk_files)} .jsonl files
    vector_store/
      ├── embeddings.npy     → {os.path.getsize(os.path.join(VECTOR_DIR, 'embeddings.npy')) / 1024 / 1024:.1f} MB
      ├── chunk_metadata.json
      ├── chunk_texts.json
      └── faiss.index        → {index_size / 1024 / 1024:.1f} MB
    """)

    print("  Sample chunks (first 3):")
    for c in all_chunks[:3]:
        preview = c["text"][:150].replace("\n", " ")
        print(f"\n    chunk_id: {c['chunk_id']}")
        print(f"    source:   {c['source_file'][:50]}")
        print(f"    category: {c['category']}, type: {c['doc_type']}")
        print(f"    tokens:   {c['token_count']}, pages: {c['page_range']}")
        print(f"    preview:  {preview}...")

    print(f"\n  Sample embeddings (first 2 vectors, first 10 dims):")
    for i in range(min(2, len(embeddings))):
        dims = ", ".join(f"{v:.4f}" for v in embeddings[i][:10])
        print(f"    Vector {i}: [{dims}, ...]")

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE")
    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    t0 = time.time()

    extract_text_from_pdfs()
    all_chunks = run_chunking()
    embeddings, model_name = generate_embeddings(all_chunks)
    index, index_size = build_faiss_index(embeddings)
    final_report(all_chunks, embeddings, model_name, index_size)

    total_time = time.time() - t0
    print(f"\nTotal pipeline time: {total_time / 60:.1f} minutes")
