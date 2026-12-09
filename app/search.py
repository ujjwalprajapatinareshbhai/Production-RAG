from uuid import UUID

from app.context_selector import (
    _query_requests_abstract,
    _query_requests_report_summary,
    classify_query_intent,
    select_context,
)
from app.qdrant_hybrid_retriever import (
    search_document_abstract,
    search_qdrant_hybrid,
)
from app.reranker import rerank_chunks


DEFAULT_CANDIDATE_LIMIT = 10
OVERVIEW_CANDIDATE_LIMIT = 60


def search_documents(
    tenant_id: UUID,
    query: str,
    limit: int = 3,
    candidate_limit: int = DEFAULT_CANDIDATE_LIMIT,
    document_id: str | None = None,
    collection_name: str | None = None,
) -> list[dict]:
    """Retrieve, rerank, and select context within one tenant."""

    if not isinstance(tenant_id, UUID):
        raise ValueError("tenant_id must be a UUID.")

    if not query or not query.strip():
        raise ValueError("Search query cannot be empty.")

    if limit < 1 or candidate_limit < 1:
        raise ValueError("Search limits must be at least 1.")

    # STEP 1: Handle explicit abstract requests directly.
    is_abstract_request = _query_requests_abstract(query)

    if is_abstract_request and document_id is not None:
        abstract_kwargs = {
            "tenant_id": tenant_id,
            "document_id": document_id,
        }

        if collection_name is not None:
            abstract_kwargs["collection_name"] = collection_name

        abstract_chunks = search_document_abstract(
            **abstract_kwargs
        )

        return abstract_chunks[:limit]

    # STEP 2: Classify the query for normal hybrid retrieval.
    intent = classify_query_intent(query)

    is_report_summary = _query_requests_report_summary(query)

    retrieval_limit = candidate_limit

    if intent == "overview" or is_report_summary:
        retrieval_limit = max(
            candidate_limit,
            OVERVIEW_CANDIDATE_LIMIT,
        )

    retrieval_kwargs = {
        "tenant_id": tenant_id,
        "query": query,
        "limit": retrieval_limit,
        "candidate_limit": retrieval_limit,
        "document_id": document_id,
    }

    if collection_name is not None:
        retrieval_kwargs["collection_name"] = collection_name

    # STEP 3: Retrieve candidates using dense + BM25 + RRF.
    candidates = search_qdrant_hybrid(**retrieval_kwargs)

    # STEP 4: Rerank candidates using the CrossEncoder.
    ranked_chunks = rerank_chunks(
        query=query,
        candidates=candidates,
        limit=retrieval_limit,
    )

    # STEP 5: Select the final context.
    return select_context(
        query=query,
        ranked_chunks=ranked_chunks,
        limit=limit,
        intent=intent,
    )