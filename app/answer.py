import time
import logging
import json
import re
from uuid import UUID
from app.answer_prompts import (
    ANSWER_SCHEMA,
    VERIFICATION_SCHEMA,
    ANSWER_SYSTEM_PROMPT,
    VERIFICATION_SYSTEM_PROMPT,
    _is_comparison_question,
    _is_overview_question,
    _build_generation_instructions,
)
from app.ollama_diagnostics import _log_ollama_metrics

from app.answer_parser import (
    _parse_json,
    _normalize_generated_answer,
)
from app.answer_verification import (
    EVIDENCE_SENTENCE_SPLIT_PATTERN,
    _evidence_tokens,
    _has_strong_lexical_support,
    _build_verification_context,
)
from app.answer_citations import (
    CITATION_GROUP_PATTERN,
    _source_ids_in_answer,
    _answer_sentences,
    _answer_claims,
    _has_valid_citations,
    _cite_abstract_sentences,
    _add_fallback_citations,
)
import ollama

from app.config import settings
from app.search import search_documents
from app.context_selector import _query_requests_abstract


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# Ollama performance settings
# ---------------------------------------------------------------------

OLLAMA_TIMEOUT_SECONDS = 600
OLLAMA_KEEP_ALIVE = "10m"

OLLAMA_NUM_CTX = 4096

ANSWER_NUM_PREDICT = 224
OVERVIEW_ANSWER_NUM_PREDICT = 512
COMPARISON_ANSWER_NUM_PREDICT = 320

VERIFICATION_NUM_PREDICT = 128


# ---------------------------------------------------------------------
# Response constants and schemas
# ---------------------------------------------------------------------

INSUFFICIENT_EVIDENCE = (
    "I could not find sufficient evidence in the available "
    "documents to answer this question reliably."
)

# ---------------------------------------------------------------------
# Citation and sentence patterns
# ---------------------------------------------------------------------


SENTENCE_SPLIT_PATTERN = re.compile(
    r"(?<=[.!?])\s+(?=(?:[A-Z0-9]|[a-z]))|[\r\n]+"
)



# ---------------------------------------------------------------------
# Question-type detection
# ---------------------------------------------------------------------


# ---------------------------------------------------------------------
# Generation context optimization
# ---------------------------------------------------------------------

GENERATION_MAX_ANCHOR_SENTENCES = 3
GENERATION_NEIGHBOR_SENTENCES = 1
GENERATION_MIN_OVERLAP_TOKENS = 2
GENERATION_MIN_QUERY_TOKENS = 2
GENERATION_MIN_REDUCTION_RATIO = 0.20


def _select_generation_sentences(
    query: str,
    source_text: str,
) -> str:
    """
    Select relevant sentences for answer generation.

    Original source text is preserved separately for citation
    and evidence verification.
    """

    if not isinstance(source_text, str) or not source_text.strip():
        return ""

    sentences = [
        sentence.strip()
        for sentence in EVIDENCE_SENTENCE_SPLIT_PATTERN.split(
            source_text.strip()
        )
        if sentence.strip()
    ]

    # Avoid unnecessary processing for short passages.
    if len(sentences) <= 3:
        return source_text

    query_tokens = _evidence_tokens(query)

    if len(query_tokens) < GENERATION_MIN_QUERY_TOKENS:
        return source_text

    scored_sentences = []

    for index, sentence in enumerate(sentences):
        sentence_tokens = _evidence_tokens(sentence)

        overlap = query_tokens.intersection(sentence_tokens)

        if len(overlap) >= GENERATION_MIN_OVERLAP_TOKENS:
            scored_sentences.append(
                (len(overlap), index)
            )

    # No reliable lexical match: preserve the complete passage.
    if not scored_sentences:
        return source_text

    # Select the strongest matching sentences.
    scored_sentences.sort(
        key=lambda item: (-item[0], item[1])
    )

    selected_indexes = set()

    for _, anchor_index in scored_sentences[
        :GENERATION_MAX_ANCHOR_SENTENCES
    ]:
        selected_indexes.add(anchor_index)

        # Include neighboring sentences to preserve context.
        for offset in range(
            1,
            GENERATION_NEIGHBOR_SENTENCES + 1,
        ):
            previous_index = anchor_index - offset
            next_index = anchor_index + offset

            if previous_index >= 0:
                selected_indexes.add(previous_index)

            if next_index < len(sentences):
                selected_indexes.add(next_index)

    selected_text = "\n".join(
        sentences[index]
        for index in sorted(selected_indexes)
    )

    # Keep the original passage if the reduction is too small.
    reduction_ratio = (
        1 - len(selected_text) / len(source_text)
    )

    if reduction_ratio < GENERATION_MIN_REDUCTION_RATIO:
        return source_text

    return selected_text

def _get_question_type(query: str) -> str:
    """
    Classify the question for answer generation.

    Comparison takes priority because comparison questions can
    contain words that also appear in overview questions.
    """

    if _is_comparison_question(query):
        return "comparison"

    if _is_overview_question(query):
        return "overview"

    return "standard"


def _get_answer_token_limit(question_type: str) -> int:
    """Return the output token budget for the question type."""

    if question_type == "overview":
        return OVERVIEW_ANSWER_NUM_PREDICT

    if question_type == "comparison":
        return COMPARISON_ANSWER_NUM_PREDICT

    return ANSWER_NUM_PREDICT


# ---------------------------------------------------------------------
# Standard insufficient-evidence response
# ---------------------------------------------------------------------

def _insufficient_response(
    query: str,
    sources: list[dict],
) -> dict:
    """Return a consistent insufficient-evidence response."""

    return {
        "question": query,
        "answer": INSUFFICIENT_EVIDENCE,
        "sources": sources,
        "insufficient_evidence": True,
    }


# ---------------------------------------------------------------------
# Abstract detection
# ---------------------------------------------------------------------

def _is_abstract_chunk(chunk: dict) -> bool:
    """Determine whether a retrieved chunk is an abstract."""

    metadata = chunk.get("metadata")

    possible_values = [
        chunk.get("section"),
        chunk.get("section_type"),
        chunk.get("chunk_type"),
        (
            metadata.get("section")
            if isinstance(metadata, dict)
            else None
        ),
        (
            metadata.get("section_type")
            if isinstance(metadata, dict)
            else None
        ),
    ]

    for value in possible_values:
        if (
            isinstance(value, str)
            and value.strip().lower() == "abstract"
        ):
            return True

    return False


# ---------------------------------------------------------------------
# Ollama client
# ---------------------------------------------------------------------

def _create_ollama_client() -> ollama.Client:
    """Create an Ollama client with an explicit timeout."""

    return ollama.Client(
        host=settings.ollama_host,
        timeout=OLLAMA_TIMEOUT_SECONDS,
    )


# ---------------------------------------------------------------------
# Main answer pipeline
# ---------------------------------------------------------------------

def answer_question(
    tenant_id: UUID,
    query: str,
    limit: int = 5,
    candidate_limit: int = 20,
    document_id: str | None = None,
) -> dict:
    """
    Retrieve, generate, and verify a document-grounded answer.

    Pipeline:
        1. Retrieve and rerank chunks.
        2. Build context and source metadata.
        3. Return an abstract directly when requested.
        4. Generate an answer.
        5. Validate citations.
        6. Apply citation fallback if needed.
        7. Perform deterministic evidence verification.
        8. Extract compact verification evidence.
        9. Use LLM evidence verification when needed.
       10. Return the verified answer.
    """

    if not isinstance(tenant_id, UUID):
        raise ValueError("tenant_id must be a UUID.")

    if not query or not query.strip():
        raise ValueError("Question cannot be empty.")

    query = query.strip()

    # -------------------------------------------------------------
    # Stage 1: Retrieve and rerank
    # -------------------------------------------------------------

    logger.warning(
        "========== DOCUMENT RETRIEVAL STARTED =========="
    )

    retrieval_started = time.perf_counter()

    chunks = search_documents(
        tenant_id=tenant_id,
        query=query,
        limit=limit,
        candidate_limit=candidate_limit,
        document_id=document_id,
    )

    retrieval_elapsed = time.perf_counter() - retrieval_started

    logger.warning(
        "========== DOCUMENT RETRIEVAL COMPLETED =========="
    )

    logger.warning(
        "Retrieval and reranking took %.2f seconds. "
        "Returned chunks: %d",
        retrieval_elapsed,
        len(chunks),
    )

    if not chunks:
        logger.warning("Retrieval returned no chunks.")
        return _insufficient_response(query, [])

    # -------------------------------------------------------------
    # Stage 2: Build context and sources
    # -------------------------------------------------------------

    context_started = time.perf_counter()

    context_parts = []
    sources = []

    for index, chunk in enumerate(chunks, start=1):
        source_id = f"S{index}"

        pages = chunk.get("source_pages") or []

        if not pages:
            start_page = chunk.get("start_page")
            end_page = chunk.get("end_page")

            if start_page is not None and end_page is not None:
                pages = list(range(start_page, end_page + 1))

            elif start_page is not None:
                pages = [start_page]

        source_text = chunk.get("text", "")

        source = {
            "source_id": source_id,
            "filename": chunk.get("filename"),
            "document_id": chunk.get("document_id"),
            "pages": sorted(set(pages)),
            "chunk_id": chunk.get("chunk_id"),
            "text": source_text,
        }

        sources.append(source)

        generation_text = _select_generation_sentences(
            query=query,
            source_text=source_text,
        )

        source_context = (
            f"[{source_id}]\n"
            f"Filename: {source['filename']}\n"
            f"PDF pages: {source['pages']}\n"
            f"Passage:\n{generation_text}"
        )

        context_parts.append(source_context)

    context = "\n\n".join(context_parts)

    context_elapsed = time.perf_counter() - context_started

    logger.info(
        "Context construction took %.2f seconds. "
        "Context characters: %d | Sources: %d",
        context_elapsed,
        len(context),
        len(sources),
    )

    valid_source_ids = {
        source["source_id"] for source in sources
    }

    # -------------------------------------------------------------
    # Stage 2.1: Direct abstract extraction
    # -------------------------------------------------------------

    if _query_requests_abstract(query):
        abstract_index = next(
            (
                index
                for index, chunk in enumerate(chunks)
                if _is_abstract_chunk(chunk)
            ),
            None,
        )

        if abstract_index is not None:
            abstract_chunk = chunks[abstract_index]

            abstract_text = abstract_chunk.get("text", "").strip()
            source_id = f"S{abstract_index + 1}"

            if abstract_text:
                direct_answer = _cite_abstract_sentences(
                    abstract_text,
                    source_id,
                )

                logger.info(
                    "Returning directly retrieved abstract."
                )

                return {
                    "question": query,
                    "answer": direct_answer,
                    "sources": sources,
                    "insufficient_evidence": False,
                }

        logger.warning(
            "Abstract requested, but no marked abstract chunk "
            "was found."
        )

    # -------------------------------------------------------------
    # Stage 3: Initialize Ollama
    # -------------------------------------------------------------

    client = _create_ollama_client()

    try:
        # ---------------------------------------------------------
        # Stage 4: Generate answer
        # ---------------------------------------------------------

        logger.warning(
            "========== ANSWER GENERATION STARTED =========="
        )

        # Detect the question type and select the appropriate
        # generation instructions and output token budget.
        question_type = _get_question_type(query)

        answer_num_predict = _get_answer_token_limit(
            question_type
        )

        generation_instructions = _build_generation_instructions(
            query
        )

        logger.warning(
            "Question type detected: %s",
            question_type,
        )

        logger.warning(
            "Model: %s | Context characters: %d | Sources: %d | "
            "Context window: %d | Max output tokens: %d",
            settings.ollama_model,
            len(context),
            len(sources),
            OLLAMA_NUM_CTX,
            answer_num_predict,
        )

        if question_type == "overview":
            logger.warning(
                "Overview question detected. "
                "Using comprehensive multi-problem instructions."
            )

        elif question_type == "comparison":
            logger.warning(
                "Comparison question detected. "
                "Adding comparison-specific generation instructions."
            )

        generation_started = time.perf_counter()

        generation_messages = [
            {
                "role": "system",
                "content": ANSWER_SYSTEM_PROMPT,
            },
            {
                "role": "user",
                "content": (
                    f"Question:\n{query}\n\n"
                    f"{generation_instructions}\n\n"
                    f"Retrieved passages:\n"
                    f"<context>\n{context}\n</context>"
                ),
            },
        ]

        generation_response = client.chat(
            model=settings.ollama_model,
            keep_alive=OLLAMA_KEEP_ALIVE,
            format=ANSWER_SCHEMA,
            options={
                "temperature": 0,
                "num_ctx": OLLAMA_NUM_CTX,
                "num_predict": answer_num_predict,
            },
            messages=generation_messages,
        )

        generation_elapsed = time.perf_counter() - generation_started

        logger.warning(
            "========== ANSWER GENERATION COMPLETED =========="
        )

        logger.warning(
            "Answer generation took %.2f seconds.",
            generation_elapsed,
        )

        _log_ollama_metrics(
            generation_response,
            "ANSWER GENERATION",
        )

        raw_generation = generation_response.message.content

        logger.info(
            "Ollama generation received. Response characters: %d",
            len(raw_generation) if isinstance(raw_generation, str) else 0,
        )

        generated = _normalize_generated_answer(raw_generation)

        answer = generated.get("answer")
        insufficient = generated.get("insufficient_evidence")

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Generated answer is missing.")

        if not isinstance(insufficient, bool):
            raise ValueError(
                "Generated insufficient_evidence must be a boolean."
            )

        answer = answer.strip()

        if insufficient:
            logger.warning(
                "Generation model classified evidence as insufficient."
            )

            return _insufficient_response(query, sources)

        # ---------------------------------------------------------
        # Stage 5: Citation validation and fallback
        # ---------------------------------------------------------

        if not _has_valid_citations(answer, valid_source_ids):
            logger.warning(
                "Generated answer has missing or invalid citations. "
                "Trying deterministic source matching."
            )

            fallback_started = time.perf_counter()

            cited_answer = _add_fallback_citations(
                answer=answer,
                sources=sources,
            )

            fallback_elapsed = time.perf_counter() - fallback_started

            logger.warning(
                "Deterministic citation fallback took %.4f seconds.",
                fallback_elapsed,
            )

            if cited_answer is None:
                logger.warning(
                    "Citation fallback could not find a matching source."
                )

                return _insufficient_response(query, sources)

            if not _has_valid_citations(
                cited_answer,
                valid_source_ids,
            ):
                logger.warning(
                    "Fallback answer failed citation validation."
                )

                return _insufficient_response(query, sources)

            answer = cited_answer

            logger.warning(
                "Deterministic citation fallback succeeded. "
                "Cited IDs: %s",
                sorted(_source_ids_in_answer(answer)),
            )

        if not _has_valid_citations(answer, valid_source_ids):
            logger.warning(
                "Answer still contains invalid citations."
            )

            return _insufficient_response(query, sources)

        cited_ids = _source_ids_in_answer(answer)

        # ---------------------------------------------------------
        # Stage 6: Build optimized verification context
        # ---------------------------------------------------------

        verification_context_started = time.perf_counter()

        original_verification_context = "\n\n".join(
            (
                f"[{source['source_id']}]\n"
                f"Filename: {source['filename']}\n"
                f"PDF pages: {source['pages']}\n"
                f"Passage:\n{source['text']}"
            )
            for source in sources
            if source["source_id"] in cited_ids
        )

        verification_context = _build_verification_context(
            answer=answer,
            sources=sources,
            cited_ids=cited_ids,
        )

        # Safety fallback: never send an empty verification context.
        if not verification_context.strip():
            logger.warning(
                "Evidence extraction returned an empty context. "
                "Using complete cited passages."
            )

            verification_context = original_verification_context

        extraction_elapsed = (
            time.perf_counter() - verification_context_started
        )

        original_chars = len(original_verification_context)
        optimized_chars = len(verification_context)

        reduction_percent = (
            ((original_chars - optimized_chars) / original_chars) * 100
            if original_chars > 0
            else 0
        )

        logger.warning(
            "Verification evidence extraction took %.4f seconds.",
            extraction_elapsed,
        )

        logger.warning(
            "Verification context optimization: "
            "Original=%d characters | Optimized=%d characters | "
            "Reduction=%.1f%% | Cited sources=%s",
            original_chars,
            optimized_chars,
            reduction_percent,
            sorted(cited_ids),
        )

        for source in sources:
            if source["source_id"] in cited_ids:
                logger.warning(
                    "Verifier source: %s | Pages: %s | Chunk: %s",
                    source["source_id"],
                    source["pages"],
                    source["chunk_id"],
                )



        # ---------------------------------------------------------
        # Stage 7: Deterministic evidence verification
        # ---------------------------------------------------------

        logger.info(
            "========== DETERMINISTIC EVIDENCE CHECK STARTED =========="
        )

        deterministic_started = time.perf_counter()

        deterministic_supported = _has_strong_lexical_support(
            answer=answer,
            sources=sources,
        )

        deterministic_elapsed = (
            time.perf_counter() - deterministic_started
        )

        logger.info(
            "Deterministic evidence check took %.4f seconds.",
            deterministic_elapsed,
        )

        logger.info(
            "Deterministic evidence check completed: supported=%s. "
            "Continuing to LLM semantic verification.",
            deterministic_supported,
        )

        # ---------------------------------------------------------
        # Stage 8: Claim-by-claim LLM evidence verification
        # ---------------------------------------------------------

        logger.warning(
            "========== CLAIM-BY-CLAIM VERIFICATION STARTED =========="
        )

        verification_started = time.perf_counter()

        claims = _answer_claims(answer)

        if not claims:
            logger.warning(
                "No verifiable claims were extracted from the answer."
            )
            return _insufficient_response(query, sources)

        known_source_ids = {
            source["source_id"]
            for source in sources
        }

        claim_records = []
        claim_evidence_sections = []

        for index, claim in enumerate(claims, start=1):
            claim_id = f"C{index}"
            claim_cited_ids = _source_ids_in_answer(claim)

            # Every claim must have valid citations.
            if (
                not claim_cited_ids
                or not claim_cited_ids.issubset(known_source_ids)
            ):
                logger.warning(
                    "Claim %s has missing or invalid citations: %s",
                    claim_id,
                    sorted(claim_cited_ids),
                )
                return _insufficient_response(query, sources)

            claim_records.append(
                {
                    "claim_id": claim_id,
                    "claim": claim,
                    "cited_source_ids": sorted(claim_cited_ids),
                }
            )

            claim_context = _build_verification_context(
                answer=claim,
                sources=sources,
                cited_ids=claim_cited_ids,
            )

            # Safety fallback for an individual claim.
            if not claim_context.strip():
                claim_context = "\n\n".join(
                    (
                        f"[{source['source_id']}]\n"
                        f"Filename: {source['filename']}\n"
                        f"PDF pages: {source['pages']}\n"
                        f"Passage:\n{source['text']}"
                    )
                    for source in sources
                    if source["source_id"] in claim_cited_ids
                )

            if not claim_context.strip():
                logger.warning(
                    "No evidence context available for claim %s.",
                    claim_id,
                )
                return _insufficient_response(query, sources)

            claim_evidence_sections.append(
                f"Claim ID: {claim_id}\n"
                f"Claim: {claim}\n"
                f"Cited source IDs: {sorted(claim_cited_ids)}\n"
                f"Evidence:\n{claim_context}"
            )

        claims_payload = json.dumps(
            claim_records,
            ensure_ascii=False,
        )

        verification_context = "\n\n".join(
            claim_evidence_sections
        )

        logger.warning(
            "Claims submitted for verification: %d",
            len(claim_records),
        )

        verification_response = client.chat(
            model=settings.ollama_model,
            keep_alive=OLLAMA_KEEP_ALIVE,
            format=VERIFICATION_SCHEMA,
            options={
                "temperature": 0,
                "num_ctx": OLLAMA_NUM_CTX,
                "num_predict": VERIFICATION_NUM_PREDICT,
            },
            messages=[
                {
                    "role": "system",
                    "content": VERIFICATION_SYSTEM_PROMPT,
                },
                {
                    "role": "user",
                    "content": (
                        f"Question:\n{query}\n\n"
                        f"Claims to verify:\n{claims_payload}\n\n"
                        f"Relevant evidence for each claim:\n"
                        f"<context>\n"
                        f"{verification_context}\n"
                        f"</context>"
                    ),
                },
            ],
        )

        verification_elapsed = (
            time.perf_counter() - verification_started
        )

        logger.warning(
            "Claim-by-claim verification took %.2f seconds.",
            verification_elapsed,
        )

        _log_ollama_metrics(
            verification_response,
            "CLAIM-BY-CLAIM EVIDENCE VERIFICATION",
        )

        raw_verification = verification_response.message.content


        try:
            verification = _parse_json(raw_verification)

        except (ValueError, TypeError):
            logger.warning(
                "Verifier returned invalid JSON. "
                "Treating the answer as unsupported."
            )
            return _insufficient_response(query, sources)

        results = (
            verification.get("results")
            if isinstance(verification, dict)
            else None
        )

        if not isinstance(results, list):
            logger.warning(
                "Verifier returned an invalid results field."
            )
            return _insufficient_response(query, sources)

        expected_claim_ids = {
            record["claim_id"]
            for record in claim_records
        }

        received_claim_ids = []

        for result in results:
            if not isinstance(result, dict):
                logger.warning(
                    "Verifier returned a malformed claim result."
                )
                return _insufficient_response(query, sources)

            claim_id = result.get("claim_id")
            supported = result.get("supported")

            if (
                not isinstance(claim_id, str)
                or not isinstance(supported, bool)
            ):
                logger.warning(
                    "Verifier returned invalid claim result fields."
                )
                return _insufficient_response(query, sources)

            received_claim_ids.append(claim_id)

        # Require exactly one verdict for every expected claim.
        if (
            len(received_claim_ids) != len(expected_claim_ids)
            or len(set(received_claim_ids)) != len(received_claim_ids)
            or set(received_claim_ids) != expected_claim_ids
        ):
            logger.warning(
                "Verifier claim coverage mismatch. "
                "Expected=%s | Received=%s",
                sorted(expected_claim_ids),
                received_claim_ids,
            )
            return _insufficient_response(query, sources)

        unsupported_ids = [
            result["claim_id"]
            for result in results
            if result["supported"] is False
        ]

        logger.warning(
            "CLAIM VERIFICATION DECISION: "
            "Total=%d | Unsupported=%s",
            len(results),
            unsupported_ids,
        )

        # Fail closed: every claim must be supported.
        if unsupported_ids:
            logger.warning(
                "Answer rejected because one or more claims "
                "were not supported by their cited evidence."
            )
            return _insufficient_response(query, sources)

        logger.warning(
            "========== CLAIM-BY-CLAIM VERIFICATION PASSED =========="
        )

        # ---------------------------------------------------------
        # Stage 9: Return verified answer
        # ---------------------------------------------------------

        return {
            "question": query,
            "answer": answer,
            "sources": sources,
            "insufficient_evidence": False,
        }

    except Exception:
        logger.exception(
            "Answer generation or verification failed."
        )
        raise
