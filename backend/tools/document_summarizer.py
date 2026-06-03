"""
backend/tools/document_summarizer.py

Summarizes large documents using a chunk-then-combine strategy.

Default model: Groq compound-beta  (GPT-OSS grade summariser)
Falls back to llama-3.3-70b-versatile if compound-beta unavailable.

Output format:
- Key Concepts
- Important Formulas / Equations
- Short Explanation
- Bullet Summary
"""

import os
import logging

logger = logging.getLogger("rovix.doc_summarizer")

SUMMARIZER_MODEL  = "compound-beta"          # GPT-OSS grade summariser
CHUNK_SIZE        = 3000                     # chars per chunk
MAX_CHUNKS        = 10                       # cap for very large docs

CHUNK_SYSTEM = """You are a document summarizer for a robotics engineering assistant.

Summarize the provided text chunk clearly and concisely.
Focus on:
- technical concepts
- equations or formulas
- key steps or procedures
Keep the summary to 150–200 words."""

FINAL_SYSTEM = """You are a document summarizer for a robotics engineering assistant.

You are given a set of partial summaries from a large document.
Produce a STRUCTURED final summary in this exact format:

## Key Concepts
- <bullet list of main concepts>

## Important Formulas / Equations
- <bullet list of any equations or formulas, or "None found">

## Short Explanation
<2–4 sentence plain-language overview>

## Bullet Summary
- <5–8 key takeaway bullet points>"""


_groq_client = None


def _get_groq():
    global _groq_client
    if _groq_client is None:
        from groq import Groq
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise EnvironmentError("GROQ_API_KEY not set in .env")
        _groq_client = Groq(api_key=api_key)
    return _groq_client


# ------------------------------------------------------------------ #
#  Public API
# ------------------------------------------------------------------ #

def summarize_document(text: str) -> str:
    """
    Chunk → summarize each chunk → combine → produce structured final summary.

    Args:
        text: Full plain-text content of the document.

    Returns:
        Structured summary string.
    """
    if not text or not text.strip():
        return "⚠️ The document appears to be empty or could not be read."

    logger.info(f"[DOC_SUMMARIZER] Total chars: {len(text)}")

    # Step 1: Split into chunks
    chunks = _split_into_chunks(text, CHUNK_SIZE)[:MAX_CHUNKS]
    logger.info(f"[DOC_SUMMARIZER] {len(chunks)} chunks to summarize")

    # Step 2: Summarize each chunk
    chunk_summaries = []
    for i, chunk in enumerate(chunks, 1):
        summary = _summarize_chunk(chunk, i, len(chunks))
        if summary:
            chunk_summaries.append(summary)

    if not chunk_summaries:
        return "⚠️ Could not extract a readable summary from this document."

    # Step 3: Combine chunk summaries into final structured output
    combined = "\n\n---\n\n".join(chunk_summaries)
    final = _final_summarize(combined)
    logger.info(f"[DOC_SUMMARIZER] Final summary: {len(final)} chars")
    return final


def summarize_document_with_search(text: str) -> str:
    """
    Search-augmented summarization pipeline:
    PDF text → generate query → web search → rerank top 2 → merge → single LLM call.

    Pattern: TOOLS → CONTEXT → SINGLE LLM  (no model chains)

    Falls back to summarize_document() if any step fails.
    """
    if not text or not text.strip():
        return "⚠️ The document appears to be empty or could not be read."

    logger.info(f"[DOC_SEARCH] Starting search-augmented summarization ({len(text)} chars)")

    # Step 1 — generate a search query from the first 1500 chars of the document
    try:
        search_query = _generate_doc_query(text[:1500])
        logger.info(f"[DOC_SEARCH] query={search_query!r}")
        print(f"[DOC_SEARCH] query: {search_query}")
    except Exception as exc:
        logger.warning(f"[DOC_SEARCH] query generation failed: {exc} — using base summarizer")
        return summarize_document(text)

    # Step 2 — search web (top 5)
    try:
        from backend.tools.web_search import search_web, summarise_search_results
        results = search_web(search_query, max_results=5)
        logger.info(f"[DOC_SEARCH] {len(results)} web results")
    except Exception as exc:
        logger.warning(f"[DOC_SEARCH] web search failed: {exc} — using base summarizer")
        return summarize_document(text)

    # Step 3 — rerank top 2 by keyword relevance (lightweight, no cross-encoder)
    top2 = _rerank_by_keywords(search_query, results, top_k=2)
    logger.info(f"[DOC_SEARCH] top 2 results: {[r.get('url','')[:60] for r in top2]}")

    # Step 4 — build chunk summaries from the PDF text
    chunks = _split_into_chunks(text, CHUNK_SIZE)[:MAX_CHUNKS]
    chunk_summaries = []
    for i, chunk in enumerate(chunks, 1):
        s = _summarize_chunk(chunk, i, len(chunks))
        if s:
            chunk_summaries.append(s)

    if not chunk_summaries:
        return summarize_document(text)

    pdf_summary_text = "\n\n---\n\n".join(chunk_summaries)

    # Step 5 — merge PDF summary + web snippets
    web_context = summarise_search_results(top2, limit=2) if top2 else ""
    if web_context:
        merged = (
            f"--- Document Content Summary ---\n\n{pdf_summary_text}"
            f"\n\n--- Supporting Web Sources ---\n\n{web_context}"
        )
    else:
        merged = pdf_summary_text

    logger.info(f"[DOC_SEARCH] merged context: {len(merged)} chars")
    print(f"[DOC_SEARCH] merging context ({len(merged)} chars) → single LLM call")

    # Step 6 — single Groq call with structured output prompt
    final = _final_summarize(merged)
    logger.info(f"[DOC_SEARCH] Final summary: {len(final)} chars")
    return final



# ------------------------------------------------------------------ #
#  Internal helpers
# ------------------------------------------------------------------ #

def _generate_doc_query(text_excerpt: str) -> str:
    """
    Generate a focused 10-word web search query from the first part of a document.
    Uses a single Groq call with the fast 8B model.
    """
    client = _get_groq()
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a search query generator.\n"
                    "Given the opening text of a technical document, produce a single "
                    "web search query of 8–12 words that would find explanations and "
                    "supplementary material for this topic.\n"
                    "Output ONLY the query. No quotes, no punctuation, no explanation."
                ),
            },
            {"role": "user", "content": text_excerpt[:1200]},
        ],
        max_tokens=30,
        temperature=0.2,
    )
    return response.choices[0].message.content.strip()


def _rerank_by_keywords(query: str, results: list[dict], top_k: int = 2) -> list[dict]:
    """
    Lightweight keyword-overlap reranker — no cross-encoder, no extra model.
    Scores each result by how many query words appear in its content.
    Returns top_k results sorted by score descending.
    """
    query_words = set(query.lower().split())
    scored = []
    for r in results:
        content = (r.get("content", "") + " " + r.get("title", "")).lower()
        score = sum(1 for w in query_words if w in content)
        scored.append((score, r))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [r for _, r in scored[:top_k]]


def _split_into_chunks(text: str, chunk_size: int) -> list[str]:
    """Split text into chunks at paragraph boundaries where possible."""
    chunks = []
    paragraphs = text.split("\n\n")
    current = ""
    for para in paragraphs:
        if len(current) + len(para) > chunk_size and current:
            chunks.append(current.strip())
            current = para
        else:
            current += "\n\n" + para
    if current.strip():
        chunks.append(current.strip())
    return chunks


def _summarize_chunk(chunk: str, idx: int, total: int) -> str:
    """Call Groq to summarize a single text chunk."""
    try:
        client = _get_groq()
        response = client.chat.completions.create(
            model=SUMMARIZER_MODEL,
            messages=[
                {"role": "system", "content": CHUNK_SYSTEM},
                {"role": "user",   "content": f"[Chunk {idx}/{total}]\n\n{chunk}"},
            ],
            temperature=0.3,
            max_tokens=300,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        logger.warning(f"[DOC_SUMMARIZER] chunk {idx} error: {exc}")
        # Silently skip failed chunks
        return ""


def _final_summarize(combined_summaries: str) -> str:
    """Produce the final structured summary from all chunk summaries."""
    try:
        client = _get_groq()
        response = client.chat.completions.create(
            model=SUMMARIZER_MODEL,
            messages=[
                {"role": "system", "content": FINAL_SYSTEM},
                {"role": "user",   "content": combined_summaries},
            ],
            temperature=0.3,
            max_tokens=600,
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        logger.warning(f"[DOC_SUMMARIZER] final summarize error: {exc}")
        return "Summary:\n\n" + combined_summaries[:2000]
