import logging
import re

from app.answer_citations import (
    CITATION_GROUP_PATTERN,
    _answer_sentences,
)


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Evidence extraction configuration
# ---------------------------------------------------------------------

EVIDENCE_SENTENCE_SPLIT_PATTERN = re.compile(
    r"(?<=[.!?])\s+|[\r\n]+"
)

VERIFICATION_MAX_ANCHOR_SENTENCES = 5
VERIFICATION_NEIGHBOR_SENTENCES = 1

VERIFICATION_FALLBACK_TO_FULL_SOURCE = True


# ---------------------------------------------------------------------
# Deterministic evidence verification configuration
# ---------------------------------------------------------------------

EVIDENCE_STOPWORDS = {
    "a", "an", "the",
    "and", "or", "but",
    "is", "are", "was", "were",
    "be", "been", "being",
    "has", "have", "had",
    "do", "does", "did",
    "of", "to", "in", "on", "at",
    "by", "for", "from", "with",
    "as", "into", "about",
    "its", "their", "his", "her",
    "this", "that", "these", "those",
}


# ---------------------------------------------------------------------
# Evidence token extraction
# ---------------------------------------------------------------------

def _evidence_tokens(text: str) -> set[str]:
    """Extract evidence tokens, retaining numbers and short entities."""

    if not isinstance(text, str):
        return set()

    words = re.findall(r"\b[a-zA-Z0-9]+\b", text.lower())

    tokens = set()

    for word in words:
        if word in EVIDENCE_STOPWORDS:
            continue

        if len(word) > 4 and word.endswith("ies"):
            word = word[:-3] + "y"

        elif (
            len(word) > 4
            and word.endswith("s")
            and not word.endswith("ss")
        ):
            word = word[:-1]

        tokens.add(word)

    return tokens


# ---------------------------------------------------------------------
# Deterministic evidence verification
# ---------------------------------------------------------------------

def _has_strong_lexical_support(
    answer: str,
    sources: list[dict],
) -> bool:
    """
    Check whether every meaningful answer token appears in the
    combined text of the sources cited for that sentence.

    Multiple cited sources are evaluated together.

    This is important for comparison questions where one source
    describes the current process and another describes the
    proposed process.
    """

    sentences = _answer_sentences(answer)

    if not sentences:
        return False

    source_by_id = {
        source["source_id"]: source
        for source in sources
        if source.get("source_id")
    }

    for sentence in sentences:

        cited_ids = set()

        for match in CITATION_GROUP_PATTERN.finditer(sentence):
            cited_ids.update(
                re.findall(r"S\d+", match.group(1))
            )

        if not cited_ids:
            logger.debug(
                "Lexical evidence check failed: sentence has no citation."
            )
            return False

        clean_sentence = CITATION_GROUP_PATTERN.sub(
            "",
            sentence,
        )

        answer_tokens = _evidence_tokens(clean_sentence)

        if not answer_tokens:
            logger.debug(
                "Lexical evidence check failed: no meaningful tokens."
            )
            return False

        # Combine evidence from every source cited in this sentence.
        combined_source_tokens = set()

        for source_id in cited_ids:
            source = source_by_id.get(source_id)

            if source is None:
                continue

            source_tokens = _evidence_tokens(
                source.get("text", "")
            )

            combined_source_tokens.update(source_tokens)

        # Compare the answer against the combined evidence.
        missing_tokens = answer_tokens - combined_source_tokens

        if missing_tokens:
            logger.info(
                "Deterministic evidence check failed. "
                "Cited sources: %s | Missing tokens: %s | "
                "Sentence: %s",
                sorted(cited_ids),
                sorted(missing_tokens),
                clean_sentence.strip(),
            )

            return False

        logger.info(
            "Deterministic evidence check passed. "
            "Combined sources: %s | "
            "All %d meaningful answer tokens are supported.",
            sorted(cited_ids),
            len(answer_tokens),
        )

    return True


# ---------------------------------------------------------------------
# Evidence sentence splitting
# ---------------------------------------------------------------------

def _split_evidence_sentences(text: str) -> list[str]:
    """Split a PDF passage into evidence sentences."""

    if not isinstance(text, str) or not text.strip():
        return []

    return [
        sentence.strip()
        for sentence in EVIDENCE_SENTENCE_SPLIT_PATTERN.split(text.strip())
        if sentence.strip()
    ]


# ---------------------------------------------------------------------
# Compact verification context
# ---------------------------------------------------------------------

def _build_verification_context(
    answer: str,
    sources: list[dict],
    cited_ids: set[str],
) -> str:
    """
    Build a compact verification context.

    For each cited source:
      1. Find the answer sentences citing that source.
      2. Score the source's individual sentences against those claims.
      3. Keep the strongest matching evidence sentences.
      4. Include neighboring sentences for context.
      5. Fall back to the complete passage if matching fails.

    Original source text is not modified.
    """

    answer_sentences = _answer_sentences(answer)

    selected_context_parts = []

    for source in sources:
        source_id = source.get("source_id")

        if source_id not in cited_ids:
            continue

        source_text = source.get("text", "")

        if not isinstance(source_text, str) or not source_text.strip():
            continue

        relevant_answer_sentences = []

        for answer_sentence in answer_sentences:
            sentence_citations = set()

            for match in CITATION_GROUP_PATTERN.finditer(
                answer_sentence
            ):
                sentence_citations.update(
                    re.findall(r"S\d+", match.group(1))
                )

            if source_id in sentence_citations:
                clean_sentence = CITATION_GROUP_PATTERN.sub(
                    "",
                    answer_sentence,
                )

                answer_tokens = _evidence_tokens(clean_sentence)

                if answer_tokens:
                    relevant_answer_sentences.append(answer_tokens)

        evidence_sentences = _split_evidence_sentences(source_text)

        if not evidence_sentences or not relevant_answer_sentences:
            if VERIFICATION_FALLBACK_TO_FULL_SOURCE:
                selected_text = source_text
            else:
                continue

        else:
            scored_sentences = []

            for index, evidence_sentence in enumerate(
                evidence_sentences
            ):
                evidence_tokens = _evidence_tokens(evidence_sentence)

                if not evidence_tokens:
                    continue

                best_score = 0.0

                for answer_tokens in relevant_answer_sentences:
                    overlap = answer_tokens.intersection(evidence_tokens)

                    score = len(overlap) / len(answer_tokens)

                    if score > best_score:
                        best_score = score

                if best_score > 0:
                    scored_sentences.append(
                        (index, best_score)
                    )

            scored_sentences.sort(
                key=lambda item: (-item[1], item[0])
            )

            anchor_indices = {
                index
                for index, _ in scored_sentences[
                    :VERIFICATION_MAX_ANCHOR_SENTENCES
                ]
            }

            if not anchor_indices:
                if VERIFICATION_FALLBACK_TO_FULL_SOURCE:
                    selected_text = source_text
                else:
                    continue

            else:
                selected_indices = set(anchor_indices)

                for index in anchor_indices:
                    for offset in range(
                        -VERIFICATION_NEIGHBOR_SENTENCES,
                        VERIFICATION_NEIGHBOR_SENTENCES + 1,
                    ):
                        neighbor_index = index + offset

                        if 0 <= neighbor_index < len(evidence_sentences):
                            selected_indices.add(neighbor_index)

                selected_text = "\n".join(
                    evidence_sentences[index]
                    for index in sorted(selected_indices)
                )

                selected_evidence_tokens = _evidence_tokens(selected_text)

                all_answer_tokens = set().union(
                    *relevant_answer_sentences
                )

                covered_tokens = all_answer_tokens.intersection(
                    selected_evidence_tokens
                )

                coverage_ratio = (
                    len(covered_tokens) / len(all_answer_tokens)
                    if all_answer_tokens
                    else 1.0
                )

                logger.info(
                    "Evidence coverage for %s: %.1f%%",
                    source_id,
                    coverage_ratio * 100,
                )

                if coverage_ratio < 0.70:
                    if VERIFICATION_FALLBACK_TO_FULL_SOURCE:
                        selected_text = source_text
                        logger.info(
                            "Using full source %s because evidence coverage "
                            "was below 70%%.",
                            source_id,
                        )

                logger.info(
                    "Evidence extraction for %s: "
                    "%d original sentences, %d selected sentences, "
                    "%d matching anchors.",
                    source_id,
                    len(evidence_sentences),
                    len(selected_indices),
                    len(anchor_indices),
                )

        selected_context_parts.append(
            f"[{source_id}]\n"
            f"Filename: {source.get('filename')}\n"
            f"PDF pages: {source.get('pages')}\n"
            f"Relevant evidence:\n{selected_text}"
        )

    return "\n\n".join(selected_context_parts)