import json
from types import SimpleNamespace
from uuid import uuid4

import app.answer as answer_module
import pytest

from app.answer import _normalize_generated_answer
from app.answer import _source_ids_in_answer
from app.answer import _has_strong_lexical_support
from app.answer import _select_generation_sentences



def test_normal_json_answer():
    content = json.dumps({
        "answer": "Company X had no defect tracking system [S1].",
        "insufficient_evidence": False,
    })

    result = _normalize_generated_answer(content)

    assert result == {
        "answer": "Company X had no defect tracking system [S1].",
        "insufficient_evidence": False,
    }



def test_unwraps_nested_json_inside_markdown_fence():
    nested_answer = {
        "answer": "Company X had no defect tracking system [S1].",
        "insufficient_evidence": False,
    }

    content = json.dumps({
        "answer": (
            "Here is the answer:\n```json\n"
            + json.dumps(nested_answer)
            + "\n```"
        ),
        "insufficient_evidence": False,
    })

    result = _normalize_generated_answer(content)

    assert result == nested_answer



def test_preserves_true_insufficient_evidence_flag():
    nested_answer = {
        "answer": (
            "I could not find sufficient evidence in the documents."
        ),
        "insufficient_evidence": True,
    }

    content = json.dumps({
        "answer": (
            "```json\n"
            + json.dumps(nested_answer)
            + "\n```"
        ),
        "insufficient_evidence": False,
    })

    result = _normalize_generated_answer(content)

    assert result == nested_answer



def test_accepts_json_inside_outer_markdown_fence():
    content = (
        '```json\n'
        '{"answer": "Supported answer.", '
        '"insufficient_evidence": false}\n'
        '```'
    )

    result = _normalize_generated_answer(content)

    assert result == {
        "answer": "Supported answer.",
        "insufficient_evidence": False,
    }


def test_extracts_json_fence_after_leading_plain_text():
    content = (
        "Here is the answer in plain text.\n\n"
        "```json\n"
        '{"answer": "Company X lacked a defect tracking system [S1].", '
        '"insufficient_evidence": false}\n'
        "```"
    )

    result = _normalize_generated_answer(content)

    assert result == {
        "answer": "Company X lacked a defect tracking system [S1].",
        "insufficient_evidence": False,
    }



def test_plain_text_fallback():
    content = "Company X had no defect tracking system."

    result = _normalize_generated_answer(content)

    assert result == {
        "answer": content,
        "insufficient_evidence": False,
    }



def test_plain_text_insufficient_evidence_fallback():
    content = (
        "I could not find sufficient evidence in the available documents."
    )

    result = _normalize_generated_answer(content)

    assert result == {
        "answer": content,
        "insufficient_evidence": True,
    }


@pytest.mark.parametrize("content", ["", "   ", None])
def test_rejects_empty_or_non_text_content(content):
    with pytest.raises(ValueError):
        _normalize_generated_answer(content)


@pytest.mark.parametrize(
    "content",
    [
        "not valid JSON {",
        "[]",
        "null",
    ],
)
def test_invalid_json_uses_plain_text_fallback(content):
    result = _normalize_generated_answer(content)

    assert result == {
        "answer": content,
        "insufficient_evidence": False,
    }



def test_source_ids_in_single_citation():
    assert _source_ids_in_answer(
        "Company X used Waterfall [S1]."
    ) == {"S1"}



def test_source_ids_in_grouped_citation():
    assert _source_ids_in_answer(
        "Company X used Waterfall [S1, S2]."
    ) == {"S1", "S2"}



def test_source_ids_in_multiple_citation_groups():
    assert _source_ids_in_answer(
        "The process was sequential [S1, S2]. "
        "Testing occurred late [S3]."
    ) == {"S1", "S2", "S3"}



def test_source_ids_ignore_unbracketed_ids():
    assert _source_ids_in_answer(
        "S9 is mentioned in prose, but the evidence is [S1]."
    ) == {"S1"}




def test_strong_lexical_support_with_exact_evidence():
    answer = "Company X had eight software developers [S1]."

    sources = [
        {
            "source_id": "S1",
            "text": "Company X had eight software developers.",
        }
    ]

    assert _has_strong_lexical_support(answer, sources) is True



def test_strong_lexical_support_with_grouped_citations():
    answer = (
        "Company X had eight developers and all had less than "
        "three years of industry experience [S1, S2]."
    )

    sources = [
        {
            "source_id": "S1",
            "text": "Company X had eight developers.",
        },
        {
            "source_id": "S2",
            "text": (
                "All developers had less than three years "
                "of industry experience."
            ),
        },
    ]

    assert _has_strong_lexical_support(answer, sources) is True



def test_rejects_answer_with_unsupported_number():
    answer = "Company X had ten software developers [S1]."

    sources = [
        {
            "source_id": "S1",
            "text": "Company X had eight software developers.",
        }
    ]

    assert _has_strong_lexical_support(answer, sources) is False



def test_rejects_valid_paraphrase_from_deterministic_checker():
    answer = "The testing process is not standardized [S1]."

    sources = [
        {
            "source_id": "S1",
            "text": "The company has no standard test process.",
        }
    ]

    # A semantic paraphrase should not be automatically approved
    # by this strict lexical checker.
    assert _has_strong_lexical_support(answer, sources) is False



def test_rejects_answer_without_citation():
    answer = "Company X had eight software developers."

    sources = [
        {
            "source_id": "S1",
            "text": "Company X had eight software developers.",
        }
    ]

    assert _has_strong_lexical_support(answer, sources) is False



def test_rejects_unknown_source_id():
    answer = "Company X had eight software developers [S2]."

    sources = [
        {
            "source_id": "S1",
            "text": "Company X had eight software developers.",
        }
    ]

    assert _has_strong_lexical_support(answer, sources) is False



def test_rejects_claim_with_no_lexical_evidence():
    answer = "Company X received excellent customer satisfaction ratings [S1]."

    sources = [
        {
            "source_id": "S1",
            "text": "Company X had eight software developers.",
        }
    ]

    assert _has_strong_lexical_support(answer, sources) is False



def test_rejects_sentence_without_citation_even_if_another_sentence_has_one():
    answer = (
        "Company X had eight software developers [S1]. "
        "The company had excellent customer satisfaction."
    )

    sources = [
        {
            "source_id": "S1",
            "text": "Company X had eight software developers.",
        }
    ]

    assert _has_strong_lexical_support(answer, sources) is False


def test_llm_verification_runs_when_deterministic_check_passes(
    monkeypatch,
):
    generation_response = {
        "answer": "Company X had eight software developers [S1].",
        "insufficient_evidence": False,
    }

    verification_response = {
        "results": [
            {
                "claim_id": "C1",
                "supported": True,
            }
        ],
    }

    class FakeOllamaClient:
        def __init__(self):
            self.call_count = 0

        def chat(self, **kwargs):
            self.call_count += 1

            if self.call_count == 1:
                content = json.dumps(generation_response)
            else:
                content = json.dumps(verification_response)

            return SimpleNamespace(
                message=SimpleNamespace(content=content)
            )

    fake_client = FakeOllamaClient()

    monkeypatch.setattr(
        answer_module,
        "search_documents",
        lambda **kwargs: [
            {
                "text": (
                    "Company X had eight software developers."
                ),
                "filename": "company-report.pdf",
                "document_id": "document-1",
                "source_pages": [1],
                "chunk_id": "chunk-1",
            }
        ],
    )

    monkeypatch.setattr(
        answer_module,
        "_create_ollama_client",
        lambda: fake_client,
    )

    monkeypatch.setattr(
        answer_module,
        "_has_strong_lexical_support",
        lambda **kwargs: True,
    )

    monkeypatch.setattr(
        answer_module,
        "_log_ollama_metrics",
        lambda *args, **kwargs: None,
    )

    result = answer_module.answer_question(
        tenant_id=uuid4(),
        query="How many software developers did Company X have?",
    )

    assert fake_client.call_count == 2
    assert result["insufficient_evidence"] is False
    assert result["answer"] == generation_response["answer"]


def test_llm_verification_rejects_contradictory_response(
    monkeypatch,
):
    generation_response = {
        "answer": "Company X had eight software developers [S1].",
        "insufficient_evidence": False,
    }

    verification_response = {
        "results": [
            {
                "claim_id": "C1",
                "supported": False,
            }
        ],
    }

    class FakeOllamaClient:
        def __init__(self):
            self.call_count = 0

        def chat(self, **kwargs):
            self.call_count += 1

            response = (
                generation_response
                if self.call_count == 1
                else verification_response
            )

            return SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps(response)
                )
            )

    fake_client = FakeOllamaClient()

    monkeypatch.setattr(
        answer_module,
        "search_documents",
        lambda **kwargs: [
            {
                "text": "Company X had eight software developers.",
                "filename": "company-report.pdf",
                "document_id": "document-1",
                "source_pages": [1],
                "chunk_id": "chunk-1",
            }
        ],
    )

    monkeypatch.setattr(
        answer_module,
        "_create_ollama_client",
        lambda: fake_client,
    )

    monkeypatch.setattr(
        answer_module,
        "_has_strong_lexical_support",
        lambda **kwargs: True,
    )

    monkeypatch.setattr(
        answer_module,
        "_log_ollama_metrics",
        lambda *args, **kwargs: None,
    )

    result = answer_module.answer_question(
        tenant_id=uuid4(),
        query="How many software developers did Company X have?",
    )

    assert fake_client.call_count == 2
    assert result["insufficient_evidence"] is True


def test_llm_verification_runs_when_deterministic_check_fails(
    monkeypatch,
):
    generation_response = {
        "answer": "Company X had eight software developers [S1].",
        "insufficient_evidence": False,
    }

    verification_response = {
        "results": [
        {
            "claim_id": "C1",
            "supported": True,
        }
        ],
    }

    class FakeOllamaClient:
        def __init__(self):
            self.call_count = 0

        def chat(self, **kwargs):
            self.call_count += 1

            if self.call_count == 1:
                content = json.dumps(generation_response)
            else:
                content = json.dumps(verification_response)

            return SimpleNamespace(
                message=SimpleNamespace(content=content)
            )

    fake_client = FakeOllamaClient()

    monkeypatch.setattr(
        answer_module,
        "search_documents",
        lambda **kwargs: [
            {
                "text": "Company X had eight software developers.",
                "filename": "company-report.pdf",
                "document_id": "document-1",
                "source_pages": [1],
                "chunk_id": "chunk-1",
            }
        ],
    )

    monkeypatch.setattr(
        answer_module,
        "_create_ollama_client",
        lambda: fake_client,
    )

    monkeypatch.setattr(
        answer_module,
        "_has_strong_lexical_support",
        lambda **kwargs: False,
    )

    monkeypatch.setattr(
        answer_module,
        "_log_ollama_metrics",
        lambda *args, **kwargs: None,
    )

    result = answer_module.answer_question(
        tenant_id=uuid4(),
        query="How many software developers did Company X have?",
    )

    assert fake_client.call_count == 2
    assert result["insufficient_evidence"] is False
    assert result["answer"] == generation_response["answer"]



@pytest.mark.parametrize(
    "verification_response",
    [
        # Missing verdict: no result for C1.
        {"results": []},

        # Duplicate verdict: C1 appears twice.
        {
            "results": [
                {"claim_id": "C1", "supported": True},
                {"claim_id": "C1", "supported": True},
            ]
        },

        # Unexpected verdict: C2 was never submitted.
        {
            "results": [
                {"claim_id": "C2", "supported": True},
            ]
        },

        # Invalid supported type: must be a Boolean.
        {
            "results": [
                {"claim_id": "C1", "supported": "true"},
            ]
        },

        # Invalid results type: must be a list.
        {"results": {"claim_id": "C1", "supported": True}},
    ],
)
def test_llm_verification_rejects_malformed_claim_verdicts(
    monkeypatch,
    verification_response,
):
    generation_response = {
        "answer": "Company X had eight software developers [S1].",
        "insufficient_evidence": False,
    }

    class FakeOllamaClient:
        def __init__(self):
            self.call_count = 0

        def chat(self, **kwargs):
            self.call_count += 1

            if self.call_count == 1:
                content = json.dumps(generation_response)
            else:
                content = json.dumps(verification_response)

            return SimpleNamespace(
                message=SimpleNamespace(content=content)
            )

    fake_client = FakeOllamaClient()

    monkeypatch.setattr(
        answer_module,
        "search_documents",
        lambda **kwargs: [
            {
                "text": "Company X had eight software developers.",
                "filename": "company-report.pdf",
                "document_id": "document-1",
                "source_pages": [1],
                "chunk_id": "chunk-1",
            }
        ],
    )

    monkeypatch.setattr(
        answer_module,
        "_create_ollama_client",
        lambda: fake_client,
    )

    monkeypatch.setattr(
        answer_module,
        "_has_strong_lexical_support",
        lambda **kwargs: False,
    )

    monkeypatch.setattr(
        answer_module,
        "_log_ollama_metrics",
        lambda *args, **kwargs: None,
    )

    result = answer_module.answer_question(
        tenant_id=uuid4(),
        query="How many software developers did Company X have?",
    )

    assert fake_client.call_count == 2
    assert result["insufficient_evidence"] is True

@pytest.mark.parametrize(
    "answer",
    [
        'Company X had eight developers [S1].',
        'Company X had eight developers [S1]',
        'Company X had eight developers [S1]."',
        'Company X had eight developers [S1].)',
        'Company X had eight developers [S1, S2].',
    ],
)
def test_accepts_valid_citation_endings(answer):
    assert answer_module._has_valid_citations(
        answer,
        {"S1", "S2"},
    ) is True


@pytest.mark.parametrize(
    "answer",
    [
        "Company X had eight developers.",
        "Company X had eight developers [S1] more text.",
        "Company X had eight developers [S3].",
    ],
)
def test_rejects_invalid_citation_endings(answer):
    assert answer_module._has_valid_citations(
        answer,
        {"S1", "S2"},
    ) is False


def test_answer_sentences_splits_lowercase_sentence_starts():
    answer = (
        "Company X had eight developers [S1]. "
        "the company had no formal testing process [S2]."
    )

    sentences = answer_module._answer_sentences(answer)

    assert len(sentences) == 2



def test_answer_sentences_handles_newlines():
    answer = (
        "Company X had eight developers [S1].\n"
        "The company had no formal testing process [S2]."
    )

    sentences = answer_module._answer_sentences(answer)

    assert len(sentences) == 2



def test_answer_sentences_does_not_split_after_abbreviation():
    answer = (
        "The company used e.g. manual testing [S1]. "
        "The process was inefficient [S2]."
    )

    sentences = answer_module._answer_sentences(answer)

    assert len(sentences) == 2


def test_generation_context_selects_relevant_sentences():
    passage = (
        "Company X was established in South Africa. "
        "The company had eight software developers. "
        "All developers had less than three years of "
        "industry experience. "
        "The office was located in Pretoria. "
        "Testing was often postponed until the end of projects. "
        "The company employed forty-three people."
    )

    result = _select_generation_sentences(
        query="What challenges did Company X face with developers?",
        source_text=passage,
    )

    assert "eight software developers" in result
    assert "less than three years" in result
    assert passage not in result



def test_generation_context_preserves_full_passage_without_match():
    passage = (
        "The organization operated several regional offices. "
        "Its annual financial report was published in March. "
        "The company expanded into three new markets. "
        "Its headquarters remained in South Africa."
    )

    result = _select_generation_sentences(
        query="What were the software testing challenges?",
        source_text=passage,
    )

    assert result == passage



def test_generation_context_preserves_short_passages():
    passage = (
        "Company X had eight developers. "
        "Testing was frequently postponed."
    )

    result = _select_generation_sentences(
        query="What testing challenges did Company X face?",
        source_text=passage,
    )

    assert result == passage



def test_generation_context_preserves_sentence_order():
    passage = (
        "The company had eight developers. "
        "Testing was frequently postponed. "
        "The organization lacked dedicated testers. "
        "The company operated in South Africa. "
        "The testing environment was inadequate."
    )

    result = _select_generation_sentences(
        query="What testing problems did the company face?",
        source_text=passage,
    )

    assert result.index("Testing was frequently postponed") < (
        result.index("lacked dedicated testers")
    )


def test_generation_context_preserves_passage_with_only_weak_match():
    passage = (
        "The company operated several regional offices. "
        "Its annual financial report was published in March. "
        "The company expanded into three new markets. "
        "Its headquarters remained in South Africa."
    )

    result = _select_generation_sentences(
        query="What company testing challenges existed?",
        source_text=passage,
    )

    assert result == passage



def test_generation_context_preserves_original_source():
    passage = (
        "Company X had eight developers. "
        "Testing was frequently postponed. "
        "The organization lacked dedicated testers. "
        "The company operated in South Africa. "
        "The testing environment was inadequate."
    )

    original_source = passage

    result = _select_generation_sentences(
        query="What testing problems did the company face?",
        source_text=passage,
    )

    assert result
    assert passage == original_source


def test_answer_sentences_handles_numbered_list_items():
    answer = (
        "1. Company X had inexperienced developers [S1].\n"
        "2. Testing was often postponed [S2]."
    )

    sentences = answer_module._answer_sentences(answer)

    assert len(sentences) == 2
    assert all(sentence.strip() for sentence in sentences)
    assert not any(sentence.strip() == "2." for sentence in sentences)
