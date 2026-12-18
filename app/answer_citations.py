import logging
import re

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# Citation fallback configuration
# ---------------------------------------------------------------------

CITATION_STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "these", "those",
    "from", "into", "their", "there", "they", "them", "then",
    "than", "when", "where", "which", "while", "who", "what",
    "does", "face", "facing", "about", "also", "because",
    "being", "been", "have", "has", "had", "were", "was",
    "are", "is", "will", "would", "could", "should", "can",
    "may", "might", "must", "not", "but", "all", "any",
    "some", "such", "more", "most", "many", "much", "very",
    "often", "only", "other", "each", "every", "both",
    "its", "our", "your", "his", "her",
    "software", "process", "company",
}

CITATION_MINIMUM_SCORE = 0.18
CITATION_MAXIMUM_SOURCES = 2
CITATION_SECONDARY_SCORE_RATIO = 0.45

# ---------------------------------------------------------------------
# Citation and sentence patterns
# ---------------------------------------------------------------------

CITATION_GROUP_PATTERN = re.compile(
    r"\[(S\d+(?:\s*,\s*S\d+)*)\]"
)

CITATION_AT_SENTENCE_END_PATTERN = re.compile(
    r"""\[(S\d+(?:\s*,\s*S\d+)*)\][.!?]?["')\]]*$"""
)

# ---------------------------------------------------------------------
# Citation validation
# ---------------------------------------------------------------------

def _source_ids_in_answer(answer: str) -> set[str]:
    """Extract IDs only from correctly formatted citation groups."""

    source_ids: set[str] = set()

    if not isinstance(answer, str):
        return source_ids

    for match in CITATION_GROUP_PATTERN.finditer(answer):
        source_ids.update(
            re.findall(r"S\d+", match.group(1))
        )

    return source_ids


def _answer_sentences(answer: str) -> list[str]:
    """Split an answer into sentence-like units while preserving numbered lists."""

    if not isinstance(answer, str) or not answer.strip():
        return []

    # Protect numbered list markers such as "1." and "2."
    list_marker = "__LIST_MARKER_DOT__"
    protected_answer = re.sub(
        r"(?<!\S)(\d+)\.(?=\s)",
        rf"\1{list_marker}",
        answer.strip(),
    )

    parts = re.split(
        r"(?<=[.!?])\s+|[\r\n]+",
        protected_answer,
    )

    abbreviations = {
        "e.g.",
        "i.e.",
        "etc.",
        "mr.",
        "mrs.",
        "ms.",
        "dr.",
        "prof.",
    }

    sentences = []

    for part in parts:
        part = part.strip().replace(list_marker, ".")

        if not part:
            continue

        if sentences:
            previous = sentences[-1].lower()

            if any(
                previous.endswith(abbreviation)
                for abbreviation in abbreviations
            ):
                sentences[-1] += " " + part
                continue

        sentences.append(part)

    return sentences

def _answer_claims(answer: str) -> list[str]:
    """
    Split an answer into independently verifiable claims.

    Preserve factual introductory sentences and numbered items.
    Exclude incomplete list-introduction headings.
    Keep citations attached only to their original claims.
    """

    if not isinstance(answer, str) or not answer.strip():
        return []

    numbered_markers = list(
        re.finditer(
            r"(?<!\w)(?<!\d)([1-9]\d{0,2})[.)][ \t]+(?=[A-Z])",
            answer,
        )
    )

    if not numbered_markers:
        return _answer_sentences(answer)

    introduction = answer[:numbered_markers[0].start()].strip()

    introduction_claims = []

    if introduction:
        if introduction.endswith(":"):
            heading_start = introduction.rfind("\n")

            if heading_start == -1:
                sentence_matches = list(
                    re.finditer(r"[.!?]\s+", introduction)
                )

                if sentence_matches:
                    split_at = sentence_matches[-1].end()
                    factual_part = introduction[:split_at].strip()
                else:
                    factual_part = ""
            else:
                factual_part = introduction[:heading_start].strip()

            if factual_part:
                introduction_claims = _answer_sentences(factual_part)
        else:
            introduction_claims = _answer_sentences(introduction)

    numbered_claims = []

    for index, marker in enumerate(numbered_markers):
        start = marker.end()

        end = (
            numbered_markers[index + 1].start()
            if index + 1 < len(numbered_markers)
            else len(answer)
        )

        claim = answer[marker.start():end].strip()

        if claim:
            numbered_claims.append(claim)

    if not numbered_claims:
        return introduction_claims

    numbered_claims = [
        re.sub(
            r"([.!?])\s+(\[S\d+(?:\s*,\s*S\d+)*\])$",
            r" \2\1",
            claim,
        )
        for claim in numbered_claims
    ]

    return introduction_claims + numbered_claims


def _has_valid_citations(
    answer: str,
    valid_source_ids: set[str],
) -> bool:
    """Require every sentence to end with a correctly placed citation."""

    sentences = _answer_claims(answer)
    cited_ids = _source_ids_in_answer(answer)

    if not sentences or not cited_ids:
        return False

    if not cited_ids.issubset(valid_source_ids):
        return False

    return all(
        CITATION_AT_SENTENCE_END_PATTERN.search(sentence) is not None
        for sentence in sentences
    )


def _cite_abstract_sentences(text: str, source_id: str) -> str:
    """Add citations to abstract sentences."""

    text = text.strip()

    if not text:
        return text

    return re.sub(
        r"(?<!\])([.!?])(?=\s|$)",
        lambda match: f" [{source_id}]{match.group(1)}",
        text,
    )


# ---------------------------------------------------------------------
# Deterministic citation fallback
# ---------------------------------------------------------------------

def _citation_tokens(text: str) -> set[str]:
    """Extract normalized meaningful words for source matching."""

    if not isinstance(text, str):
        return set()

    words = re.findall(r"\b[a-zA-Z]{3,}\b", text.lower())

    tokens = set()

    for word in words:
        if word in CITATION_STOPWORDS:
            continue

        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"

        elif (
            len(word) > 4
            and word.endswith("s")
            and not word.endswith("ss")
        ):
            word = word[:-1]

        if word not in CITATION_STOPWORDS:
            tokens.add(word)

    return tokens


def _find_relevant_sources(
    sentence: str,
    sources: list[dict],
    minimum_score: float = CITATION_MINIMUM_SCORE,
    maximum_sources: int = CITATION_MAXIMUM_SOURCES,
) -> list[str]:
    """Find the strongest matching sources for an answer sentence."""

    sentence = CITATION_GROUP_PATTERN.sub("", sentence)

    sentence_tokens = _citation_tokens(sentence)

    if not sentence_tokens:
        return []

    scored_sources = []

    for source in sources:
        source_id = source.get("source_id")
        source_text = source.get("text", "")

        if not source_id or not isinstance(source_text, str):
            continue

        source_tokens = _citation_tokens(source_text)

        if not source_tokens:
            continue

        overlap = sentence_tokens.intersection(source_tokens)

        score = len(overlap) / len(sentence_tokens)

        if score >= minimum_score:
            scored_sources.append((source_id, score))

    if not scored_sources:
        return []

    scored_sources.sort(
        key=lambda item: (
            (-item[1], int(item[0][1:]))
            if re.fullmatch(r"S\d+", item[0])
            else (-item[1], item[0])
        )
    )

    best_source_id, best_score = scored_sources[0]

    selected_sources = [best_source_id]

    secondary_threshold = max(
        minimum_score,
        best_score * CITATION_SECONDARY_SCORE_RATIO,
    )

    for source_id, score in scored_sources[1:]:
        if len(selected_sources) >= maximum_sources:
            break

        if score >= secondary_threshold:
            selected_sources.append(source_id)

    logger.debug(
        "Citation matching: sentence=%r | selected=%s | "
        "scores=%s | secondary threshold=%.3f",
        sentence,
        selected_sources,
        scored_sources,
        secondary_threshold,
    )

    return selected_sources


def _add_fallback_citations(
    answer: str,
    sources: list[dict],
) -> str | None:
    """Attach relevant citations to every answer sentence."""

    if not isinstance(answer, str) or not answer.strip():
        return None

    sentences = _answer_claims(answer)

    if not sentences:
        return None

    cited_sentences = []

    for sentence in sentences:
        clean_sentence = CITATION_GROUP_PATTERN.sub(
            "",
            sentence,
        ).strip()

        if not clean_sentence:
            continue

        relevant_source_ids = _find_relevant_sources(
            sentence=clean_sentence,
            sources=sources,
        )

        if not relevant_source_ids:
            logger.warning(
                "Fallback citation matching failed for sentence: %s",
                clean_sentence,
            )
            return None

        citation = "[" + ", ".join(relevant_source_ids) + "]"

        if re.search(r"[.!?]$", clean_sentence):
            cited_sentence = re.sub(
                r"([.!?])$",
                lambda match: f" {citation}{match.group(1)}",
                clean_sentence,
            )
        else:
            cited_sentence = f"{clean_sentence} {citation}"

        cited_sentences.append(cited_sentence)

        logger.info(
            "Fallback citations assigned to sentence: %s | Sources: %s",
            clean_sentence,
            relevant_source_ids,
        )

    if not cited_sentences:
        return None

    return " ".join(cited_sentences)
