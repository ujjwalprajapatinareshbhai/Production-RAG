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
    """Build compact verification context from evidence relevant to each claim."""

    verification_parts = []

    for source in sources:
        source_id = source.get("source_id")

        if source_id not in cited_ids:
            continue

        source_text = (source.get("text") or "").strip()

        if not source_text:
            continue

        relevant_answer_sentences = []

        # Find every answer sentence that cites this source.
        for sentence in _answer_sentences(answer):
            citation_matches = list(
                CITATION_GROUP_PATTERN.finditer(sentence)
            )

            if not citation_matches:
                continue

            cited_source_ids = set()

            for citation_match in citation_matches:
                cited_source_ids.update(
                    re.findall(r"S\d+", citation_match.group(0))
                )

            if source_id not in cited_source_ids:
                continue

            claim_text = CITATION_GROUP_PATTERN.sub("", sentence).strip()
            claim_tokens = _evidence_tokens(claim_text)

            if claim_tokens:
                relevant_answer_sentences.append(claim_tokens)

        evidence_sentences = _split_evidence_sentences(source_text)

        if not evidence_sentences or not relevant_answer_sentences:
            logger.warning(
                "Full-source fallback for %s: evidence_sentences=%d, "
                "relevant_answer_sentences=%d",
                source_id,
                len(evidence_sentences),
                len(relevant_answer_sentences),
            )

            if VERIFICATION_FALLBACK_TO_FULL_SOURCE:
                selected_text = source_text
            else:
                continue

        else:
            evidence_token_sets = [
                _evidence_tokens(sentence)
                for sentence in evidence_sentences
            ]

            # Rank evidence separately for every answer claim.
            claim_matches = []

            for claim_tokens in relevant_answer_sentences:
                scored_sentences = []

                for index, evidence_tokens in enumerate(
                    evidence_token_sets
                ):
                    if not evidence_tokens:
                        continue

                    overlap = claim_tokens.intersection(evidence_tokens)

                    if not overlap:
                        continue

                    score = len(overlap) / len(claim_tokens)

                    scored_sentences.append((score, index))

                scored_sentences.sort(
                    key=lambda item: item[0],
                    reverse=True,
                )

                claim_matches.append(scored_sentences)

            # Every claim must have at least one matching evidence sentence.
            unmatched_claims = [
                index
                for index, matches in enumerate(claim_matches)
                if not matches
            ]

            if unmatched_claims:
                logger.warning(
                    "Full-source fallback for %s: "
                    "%d answer claims have no lexical evidence match.",
                    source_id,
                    len(unmatched_claims),
                )

                if VERIFICATION_FALLBACK_TO_FULL_SOURCE:
                    selected_text = source_text
                else:
                    continue

            else:
                selected_indices = set()

                # First, select the strongest sentence for every claim.
                for matches in claim_matches:
                    selected_indices.add(matches[0][1])

                # Then add additional evidence sentences, up to the limit.
                while len(selected_indices) < VERIFICATION_MAX_ANCHOR_SENTENCES:
                    added_sentence = False

                    for matches in claim_matches:
                        for _, index in matches:
                            if index not in selected_indices:
                                selected_indices.add(index)
                                added_sentence = True
                                break

                        if len(selected_indices) >= VERIFICATION_MAX_ANCHOR_SENTENCES:
                            break

                    if not added_sentence:
                        break

                # Include neighboring sentences for useful context.
                expanded_indices = set(selected_indices)

                for index in selected_indices:
                    for offset in range(
                        1,
                        VERIFICATION_NEIGHBOR_SENTENCES + 1,
                    ):
                        previous_index = index - offset
                        next_index = index + offset

                        if previous_index >= 0:
                            expanded_indices.add(previous_index)

                        if next_index < len(evidence_sentences):
                            expanded_indices.add(next_index)

                selected_text = "\n".join(
                    evidence_sentences[index]
                    for index in sorted(expanded_indices)
                )

                logger.info(
                    "Evidence selection for %s: claims=%d, "
                    "anchor_sentences=%d, selected_sentences=%d, "
                    "total_sentences=%d",
                    source_id,
                    len(relevant_answer_sentences),
                    len(selected_indices),
                    len(expanded_indices),
                    len(evidence_sentences),
                )

        filename = source.get("filename", "Unknown")
        pages = source.get("pages", "Unknown")

        verification_parts.append(
            f"[{source_id}] {filename} (pages: {pages})\n"
            f"Relevant evidence:\n{selected_text}"
        )

    return "\n\n".join(verification_parts)