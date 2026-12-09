
import json
import logging
import math
import re

import ollama


logger = logging.getLogger(__name__)

INTENT_MODEL = "llama3.2:1b"

VALID_INTENTS = {
    "overview",
    "specific_detail",
    "comparison",
    "other",
}

# Context selection settings.
MIN_SPECIFIC_DETAIL_CHUNKS = 2
SPECIFIC_DETAIL_SCORE_GAP = 1.5

# Overview context selection settings.
OVERVIEW_MAX_CHUNKS = 5
OVERVIEW_MIN_CHUNKS = 3
OVERVIEW_SIMILARITY_THRESHOLD = 0.80

# Ignore common words when measuring text overlap.
STOP_WORDS = {
    "about", "after", "again", "against", "also",
    "among", "because", "been", "before", "being",
    "between", "both", "could", "does", "during",
    "each", "from", "have", "having", "into",
    "itself", "more", "most", "other", "over",
    "same", "should", "some", "such", "than",
    "that", "their", "them", "then", "there",
    "these", "they", "this", "those", "through",
    "under", "very", "were", "what", "when",
    "where", "which", "while", "with", "would",
    "your",
}


def classify_query_intent(query: str) -> str:
    """Classify a document question using local rules and Ollama."""

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if _is_overview_question(query):
        detail_indicators = (
            "%",
            "percent",
            "percentage",
            "how many",
            "how much",
            "what number",
            "exact number",
            "specific number",
            "failure rate",
            "success rate",
            "average",
            "total",
            "count",
            "year",
            "date",
        )

        normalized_query = query.lower()

        has_detail_request = any(
            indicator in normalized_query
            for indicator in detail_indicators
        )

        if not has_detail_request:
            logger.info(
                "Intent classified as overview using rule-based detection."
            )
            return "overview"

    try:
        response = ollama.chat(
            model=INTENT_MODEL,
            format="json",
            options={"temperature": 0},
            messages=[
                {
                    "role": "system",
                    "content": """You classify questions about a document into exactly one intent.

Choose one of these intents:

- overview: asks for the document's overall purpose, main goal,
  motivation, broad challenges, key findings, major problems,
  overall conclusions, or a summary of the big picture.

- specific_detail: asks for a particular fact, percentage, date,
  named method, specific process, individual finding, or precise
  detail that can be answered directly from a particular passage.

- comparison: asks to compare two or more methods, items, ideas,
  organizations, or approaches.

- other: questions that do not fit the categories above.

Return only a valid JSON object:
{"intent": "overview"}

Do not include explanations or Markdown."""
                },
                {
                    "role": "user",
                    "content": query.strip(),
                },
            ],
        )

        raw_output = response.message.content.strip()
        result = json.loads(raw_output)

        if not isinstance(result, dict):
            logger.warning(
                "Intent classifier returned a non-object JSON value."
            )
            return "other"

        intent = result.get("intent")

        if not isinstance(intent, str) or intent not in VALID_INTENTS:
            logger.warning(
                "Intent classifier returned an invalid intent."
            )
            return "other"

        return intent

    except json.JSONDecodeError:
        logger.warning("Intent classifier returned invalid JSON.")
        return "other"

    except Exception:
        logger.exception(
            "Local Ollama intent classification failed; "
            "using fallback intent."
        )
        return "other"


def _is_overview_question(query: str) -> bool:
    """Detect broad questions asking about overall problems or challenges."""

    query_lower = query.lower().strip()

    overview_patterns = (
        "what problems",
        "what are the problems",
        "what challenges",
        "what are the challenges",
        "main challenges",
        "major challenges",
        "key challenges",
        "main problems",
        "major problems",
        "key problems",
        "overall problems",
        "overall challenges",
    )

    return any(
        pattern in query_lower
        for pattern in overview_patterns
    )


def _query_requests_report_summary(query: str) -> bool:
    """Return True when the question requests an abstract or report summary."""

    query_lower = query.lower().strip()

    summary_phrases = (
        "abstract",
        "give me the abstract",
        "provide the abstract",
        "show me the abstract",
        "overall purpose",
        "main purpose of this report",
        "main goal of this report",
        "purpose of this study",
        "purpose of this report",
        "purpose of this research",
        "objective of this study",
        "objective of this report",
        "objective of this research",
        "goal of this study",
        "goal of this research",
        "why was this study",
        "why was the study",
        "why was this research",
        "why was the research",
        "why was this report",
        "why was the report",
        "summarize this report",
        "summarise this report",
        "summary of this report",
        "summarize the report",
        "summarise the report",
        "overall summary",
        "key findings of this research",
        "overall conclusions",
    )

    return any(
        phrase in query_lower
        for phrase in summary_phrases
    )


def _query_requests_abstract(query: str) -> bool:
    """Return True when the user explicitly requests the document abstract."""

    query_lower = query.lower().strip()

    abstract_phrases = (
        "abstract",
        "give me the abstract",
        "provide the abstract",
        "show me the abstract",
        "display the abstract",
        "fetch the abstract",
        "what is the abstract",
        "tell me the abstract",
        "document abstract",
        "research abstract",
        "paper abstract",
    )

    return any(
        phrase in query_lower
        for phrase in abstract_phrases
    )


def _get_reranker_score(chunk: dict) -> float | None:
    """Safely retrieve a finite CrossEncoder score from a chunk."""

    score = chunk.get("reranker_score")

    if score is None:
        return None

    try:
        score = float(score)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(score):
        return None

    return score


def _get_chunk_tokens(chunk: dict) -> set[str]:
    """Extract meaningful tokens from a chunk."""

    text = chunk.get("text") or ""

    tokens = re.findall(
        r"\b[a-zA-Z0-9]+\b",
        text.lower(),
    )

    return {
        token
        for token in tokens
        if len(token) > 2 and token not in STOP_WORDS
    }


def _calculate_text_similarity(
    first_tokens: set[str],
    second_tokens: set[str],
) -> float:
    """Calculate Jaccard similarity between two chunks."""

    if not first_tokens or not second_tokens:
        return 0.0

    intersection = len(first_tokens & second_tokens)
    union = len(first_tokens | second_tokens)

    if union == 0:
        return 0.0

    return intersection / union


def _select_overview_context(
    ranked_chunks: list[dict],
    limit: int,
) -> list[dict]:
    """
    Select diverse evidence for overview questions.

    Preserve high-scoring chunks while avoiding excessive
    duplication between selected passages.
    """

    target_limit = min(
        limit,
        OVERVIEW_MAX_CHUNKS,
        len(ranked_chunks),
    )

    if target_limit <= 1:
        return ranked_chunks[:target_limit]

    selected = []
    selected_tokens = []

    # First pass: choose high-ranking, non-duplicate chunks.
    for chunk in ranked_chunks:
        if len(selected) >= target_limit:
            break

        chunk_tokens = _get_chunk_tokens(chunk)

        is_duplicate = any(
            _calculate_text_similarity(
                chunk_tokens,
                existing_tokens,
            ) >= OVERVIEW_SIMILARITY_THRESHOLD
            for existing_tokens in selected_tokens
        )

        if is_duplicate:
            continue

        selected.append(chunk)
        selected_tokens.append(chunk_tokens)

    # Second pass: add only enough chunks to reach the minimum.
    minimum_target = min(
        OVERVIEW_MIN_CHUNKS,
        target_limit,
    )

    if len(selected) < minimum_target:
        selected_ids = {
            id(chunk)
            for chunk in selected
        }

        for chunk in ranked_chunks:
            if len(selected) >= minimum_target:
                break

            if id(chunk) in selected_ids:
                continue

            selected.append(chunk)
            selected_ids.add(id(chunk))

    logger.info(
        "Overview context selection: selected %d of %d ranked chunks. "
        "Target limit: %d. Similarity threshold: %.2f.",
        len(selected),
        len(ranked_chunks),
        target_limit,
        OVERVIEW_SIMILARITY_THRESHOLD,
    )

    return selected


def _select_specific_detail_context(
    ranked_chunks: list[dict],
    limit: int,
) -> list[dict]:
    """
    Select specific-detail evidence using relative reranker scores.

    Always preserve at least two chunks when available.
    Additional chunks are included when their scores are close
    to the highest-ranked chunk.
    """

    if len(ranked_chunks) <= limit:
        return ranked_chunks

    scores = [
        _get_reranker_score(chunk)
        for chunk in ranked_chunks[:limit]
    ]

    if any(score is None for score in scores):
        logger.warning(
            "Missing or invalid reranker scores; "
            "using the original context selection."
        )
        return ranked_chunks[:limit]

    best_score = scores[0]

    minimum_chunks = min(
        MIN_SPECIFIC_DETAIL_CHUNKS,
        limit,
        len(ranked_chunks),
    )

    selected = ranked_chunks[:minimum_chunks]

    for index in range(minimum_chunks, limit):
        score = scores[index]
        score_gap = best_score - score

        if score_gap > SPECIFIC_DETAIL_SCORE_GAP:
            break

        selected.append(ranked_chunks[index])

    logger.info(
        "Adaptive context selection: selected %d of %d chunks. "
        "Best score: %.4f. Score gap threshold: %.2f.",
        len(selected),
        min(limit, len(ranked_chunks)),
        best_score,
        SPECIFIC_DETAIL_SCORE_GAP,
    )

    return selected


def select_context(
    query: str,
    ranked_chunks: list[dict],
    limit: int = 3,
    intent: str | None = None,
) -> list[dict]:
    """Select relevant passages according to query intent and reranker scores."""

    if not query or not query.strip():
        raise ValueError("Query cannot be empty.")

    if limit < 1:
        raise ValueError("limit must be at least 1.")

    if not ranked_chunks:
        return []

    if intent == "overview":
        return _select_overview_context(
            ranked_chunks=ranked_chunks,
            limit=limit,
        )

    if intent == "comparison":
        return ranked_chunks[:limit]

    if intent == "specific_detail":
        return _select_specific_detail_context(
            ranked_chunks=ranked_chunks,
            limit=limit,
        )

    return ranked_chunks[:limit]
