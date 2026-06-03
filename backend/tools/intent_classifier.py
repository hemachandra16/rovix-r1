"""
backend/tools/intent_classifier.py

AI-powered intent classification + query rewriting for Rovix.

Uses Groq's llama-3.1-8b-instant (ultra-fast, low-token) on a SEPARATE
API key (GROQ_CLASSIFIER_API_KEY) so it doesn't eat into the main key.

Intents returned by classify_intent():
  CHAT          – greeting / casual conversation
  THEORY        – robotics concepts, explanations, definitions
  CODING        – programming, debugging, installation
  MATH_CALC     – pure mathematical computation / equation solving
  MATH_CODE     – math computation that also requires code
  DOCUMENT      – uploaded document operations
  RESEARCH_WEB  – latest news, comparisons, web-search queries

rewrite_query() returns a list of 3 optimised Tavily search queries.
"""

import os
import logging

logger = logging.getLogger("rovix.intent")

# ------------------------------------------------------------------ #
#  Lazy Groq client — uses CLASSIFIER key only
# ------------------------------------------------------------------ #

CLASSIFIER_MODEL = "llama-3.1-8b-instant"

_clf_client = None


def _get_clf_client():
    global _clf_client
    if _clf_client is None:
        from groq import Groq
        api_key = os.getenv("GROQ_CLASSIFIER_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GROQ_CLASSIFIER_API_KEY not set in .env — "
                "add it so the intent classifier uses a separate token budget."
            )
        _clf_client = Groq(api_key=api_key)
    return _clf_client


# ------------------------------------------------------------------ #
#  Intent classifier
# ------------------------------------------------------------------ #

INTENT_SYSTEM_PROMPT = """You are an intent classifier for an AI assistant.

Classify the user's request into exactly ONE of these intents:

CHAT         – casual conversation, greetings, small talk.
THEORY       – concept explanations, academic questions, definitions. Also use for robotics concepts, kinematics, control systems.
CODING       – programming questions, installation commands, debugging. NOT involving pure math computation.
MATH_CALC    – pure mathematical calculation, matrix operations, equation solving. No code requested.
MATH_CODE    – mathematical computation where the user also wants Python/numpy code implementation.
DOCUMENT     – requests about an uploaded document (summarize, explain, question about a file).
RESEARCH_WEB – latest news, recent products, comparisons, things requiring current web search.

Rules:
- If the query mentions "python code" or "implementation" AND a math topic → MATH_CODE
- If the query asks to compute/calculate/solve with no code request → MATH_CALC
- If the query mentions a file path or "summarize document" → DOCUMENT
- Return ONLY the intent label. Nothing else. No punctuation. No explanation.

Examples:
"python code to compute determinant" → MATH_CODE
"compute the determinant of [[1,2],[3,4]]" → MATH_CALC
"how do I install ROS2 humble" → CODING
"what is inverse kinematics" → THEORY
"summarize my uploaded pdf" → DOCUMENT
"latest robots 2024" → RESEARCH_WEB
"hello" → CHAT"""

# All valid intents the classifier may return
VALID_INTENTS = {
    "CHAT", "THEORY", "CODING", "MATH_CALC", "MATH_CODE", "DOCUMENT", "RESEARCH_WEB",
    # Backward-compat aliases for any stale routing checks
    "GREETING", "ROBOTICS_KNOWLEDGE", "MATH",
}

# Map old labels to new canonical labels (in case model returns old names)
INTENT_ALIASES: dict[str, str] = {
    "GREETING":           "CHAT",
    "ROBOTICS_KNOWLEDGE": "THEORY",
    "MATH":               "MATH_CALC",
}


def classify_intent(query: str, fallback: str = "THEORY") -> str:
    """
    Classify user query into one of the 7 intents.
    Returns fallback intent on any API error so the pipeline never crashes.
    New labels: CHAT, THEORY, CODING, MATH_CALC, MATH_CODE, DOCUMENT, RESEARCH_WEB
    """
    try:
        client = _get_clf_client()
        response = client.chat.completions.create(
            model=CLASSIFIER_MODEL,
            messages=[
                {"role": "system", "content": INTENT_SYSTEM_PROMPT},
                {"role": "user",   "content": query},
            ],
            max_tokens=15,
            temperature=0.0,
        )
        raw = response.choices[0].message.content.strip().upper()
        # Resolve aliases first (old labels → new canonical)
        raw = INTENT_ALIASES.get(raw, raw)
        # Accept partial match in case model adds a word
        for intent in VALID_INTENTS:
            if raw.startswith(intent):
                canonical = INTENT_ALIASES.get(intent, intent)
                print(f"Intent: {canonical}")
                logger.info(f"[INTENT] {canonical!r} ← {query[:60]!r}")
                return canonical
        logger.warning(f"[INTENT] unexpected label {raw!r} — using {fallback}")
        return fallback
    except Exception as exc:
        logger.warning(f"[INTENT] classifier error: {exc} — using {fallback}")
        return fallback


# ------------------------------------------------------------------ #
#  Query rewriter — 3 optimised Tavily queries
# ------------------------------------------------------------------ #

REWRITE_SYSTEM_PROMPT = """You are a search query optimiser for a robotics AI assistant.

Given a user question, generate exactly 3 concise, technical web search queries.
Each query should target a different angle of the topic.
Remove conversational filler. Add technical keywords, years, and brand names where relevant.

Format your response as exactly 3 lines, each starting with a number:
1. <query>
2. <query>
3. <query>

Nothing else."""


def rewrite_query(user_query: str) -> list[str]:
    """
    Expand one natural-language query into 3 optimised search queries.
    Returns a list of 3 strings. Falls back to [user_query] × 3 on error.
    """
    try:
        client = _get_clf_client()
        prompt = f"User query: {user_query}\n\nSearch queries:"
        response = client.chat.completions.create(
            model=CLASSIFIER_MODEL,
            messages=[
                {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            max_tokens=120,
            temperature=0.3,
        )
        raw = response.choices[0].message.content.strip()
        lines = [
            ln.lstrip("0123456789. ").strip()
            for ln in raw.splitlines()
            if ln.strip() and ln.strip()[0].isdigit()
        ]
        queries = [q for q in lines if q][:3]
        # Pad to 3 if model returned fewer
        while len(queries) < 3:
            queries.append(user_query)
        print(f"Rewritten queries: {queries}")
        logger.info(f"[REWRITE] {queries}")
        return queries
    except Exception as exc:
        logger.warning(f"[REWRITE] rewrite error: {exc} — using original query × 3")
        return [user_query, user_query, user_query]


# ------------------------------------------------------------------ #
#  Coding-specific query rewriter — 5 source-targeted queries
# ------------------------------------------------------------------ #

CODING_REWRITE_PROMPT = """You are a search query specialist for a coding assistant.

Given a coding/installation/debugging question, generate exactly 5 search queries.
Each query must target a different source type:

1. Official documentation (docs page, official guide)
2. GitHub repository examples (code examples, usage)
3. GitHub issues debugging (bug reports, error fixes)
4. StackOverflow solution (question answers)
5. General technical tutorial (step-by-step guide)

Rules:
- Be very specific and technical.
- Include version numbers if present in the question.
- Prefer package manager commands (apt, pip, npm) over source builds unless asked.
- Remove all conversational words.

Format (exactly 5 numbered lines, nothing else):
1. <query>
2. <query>
3. <query>
4. <query>
5. <query>"""


def rewrite_coding_query(user_query: str) -> list[str]:
    """
    Generate 5 source-targeted search queries for coding/installation/debugging questions.
    Targets: official docs, GitHub repo, GitHub issues, StackOverflow, tutorials.
    Falls back to rewrite_query() on any error.
    """
    try:
        client = _get_clf_client()
        prompt = f"Coding question: {user_query}\n\nSearch queries:"
        response = client.chat.completions.create(
            model=CLASSIFIER_MODEL,
            messages=[
                {"role": "system", "content": CODING_REWRITE_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            max_tokens=200,
            temperature=0.2,
        )
        raw = response.choices[0].message.content.strip()
        lines = [
            ln.lstrip("0123456789. ").strip()
            for ln in raw.splitlines()
            if ln.strip() and ln.strip()[0].isdigit()
        ]
        queries = [q for q in lines if q][:5]
        # Pad to 5 if model returned fewer
        while len(queries) < 5:
            queries.append(user_query)
        print(f"[Coding Rewrite] generated queries:")
        for i, q in enumerate(queries, 1):
            print(f"  {i}. {q}")
        logger.info(f"[CODING_REWRITE] {queries}")
        return queries
    except Exception as exc:
        logger.warning(f"[CODING_REWRITE] error: {exc} — falling back to rewrite_query()")
        return rewrite_query(user_query)


# ------------------------------------------------------------------ #
#  Official source boost — small authority score for trusted domains
# ------------------------------------------------------------------ #

OFFICIAL_DOMAINS = [
    "docs.ros.org", "wiki.ros.org", "ros.org",
    "github.com", "raw.githubusercontent.com",
    "stackoverflow.com", "askubuntu.com",
    "ubuntu.com", "packages.ubuntu.com",
    "nvidia.com", "developer.nvidia.com",
    "pytorch.org", "tensorflow.org",
    "arduino.cc", "esp-idf.readthedocs.io",
    "readthedocs.io", "readthedocs.org",
    "pypi.org", "npmjs.com", "hub.docker.com",
]

OFFICIAL_BOOST = 0.5    # small additive boost, not a filter


def boost_official_sources(docs: list[dict]) -> list[dict]:
    """
    Apply a small relevance boost to results from trusted official domains.
    Only affects rerank_score — does NOT filter out any results.
    Must be called AFTER reranking so score field already exists.
    """
    for doc in docs:
        url = doc.get("url", "").lower()
        if any(domain in url for domain in OFFICIAL_DOMAINS):
            doc["rerank_score"] = doc.get("rerank_score", 0.0) + OFFICIAL_BOOST
            logger.debug(f"[BOOST] +{OFFICIAL_BOOST} for {url[:60]}")
    # Re-sort after boost
    docs.sort(key=lambda x: x.get("rerank_score", 0.0), reverse=True)
    return docs
