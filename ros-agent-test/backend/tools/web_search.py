"""
backend/tools/web_search.py
Hybrid retrieval: Tavily web search + Groq GPT-OSS summarisation.

Used as a fallback / augmentation layer on top of local RAG.
Called only from pipeline.py — do NOT import this at module level in rag.py.
"""

import os
import logging

logger = logging.getLogger("rovix.web_search")

# ------------------------------------------------------------------ #
#  Lazy clients — instantiated on first call so startup isn't blocked
# ------------------------------------------------------------------ #

_tavily_client = None
_groq_client   = None


def _get_tavily():
    global _tavily_client
    if _tavily_client is None:
        from tavily import TavilyClient
        api_key = os.getenv("TAVILY_API_KEY")
        if not api_key:
            raise EnvironmentError("TAVILY_API_KEY not set in .env")
        _tavily_client = TavilyClient(api_key=api_key)
    return _tavily_client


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
#  Public helpers
# ------------------------------------------------------------------ #

def search_web(query: str, max_results: int = 5) -> list[dict]:
    """
    Run a Tavily web search and return a list of result dicts.
    Each dict has keys: title, url, content, score.
    Returns [] on any error so the pipeline never crashes.
    """
    try:
        client = _get_tavily()
        logger.info(f"[WEB] Tavily search: {query[:80]!r}  max={max_results}")
        response = client.search(
            query=query,
            search_depth="basic",
            max_results=max_results,
        )
        results = response.get("results", [])
        logger.info(f"[WEB] {len(results)} results returned")
        return results
    except Exception as exc:
        logger.warning(f"[WEB] Tavily search failed: {exc}")
        return []


def summarise_search_results(results: list[dict], limit: int = 3) -> str:
    """
    Build a plain-text context block from Tavily search results.
    Used to inject web content into DeepSeek prompts.
    """
    context = ""
    for r in results[:limit]:
        title   = r.get("title", "Untitled")
        url     = r.get("url", "")
        content = r.get("content", "").strip()
        context += f"Source: {title}\nURL: {url}\n{content}\n\n"
    return context.strip()


def summarise_with_gpt(query: str, context: str, system_override: str | None = None) -> str:
    """
    Use Groq's GPT-OSS model to produce a direct answer from web context.
    Called only when RAG confidence is too low to use DeepSeek+RAG.

    Optional system_override: replaces the default system prompt (e.g. for teaching mode).
    """
    if system_override:
        system_prompt = system_override.strip()
        user_content   = (
            f"Context:\n{context}\n\nQuestion:\n{query}" if context.strip()
            else query
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_content},
        ]
    else:
        prompt = f"""You are a highly knowledgeable robotics and engineering assistant.
Summarise the following web sources and answer the question clearly and accurately.
Be concise (under 300 words). Mention sources by name where relevant.

Sources:
{context}

Question:
{query}
"""
        messages = [{"role": "user", "content": prompt}]

    try:
        client  = _get_groq()
        logger.info("[WEB] Calling GPT-OSS summariser via Groq")
        response = client.chat.completions.create(
            model="compound-beta",
            messages=messages,
            max_tokens=512,
            temperature=0.4,
        )
        answer = response.choices[0].message.content.strip()
        logger.info(f"[WEB] GPT-OSS reply ({len(answer)} chars)")
        return answer
    except Exception as exc:
        logger.warning(f"[WEB] GPT-OSS summariser failed: {exc} — returning raw context")
        return f"Here is what I found:\n\n{context}" if context.strip() else ""
