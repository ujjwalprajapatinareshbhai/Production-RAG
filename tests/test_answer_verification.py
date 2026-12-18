import pytest

from app.answer_verification import (
    _build_verification_context,
)

from app.answer_citations import _answer_claims

def make_source(source_id, text):
    return {
        "source_id": source_id,
        "filename": f"{source_id}.pdf",
        "pages": [1],
        "text": text,
    }


def test_selects_evidence_for_each_answer_claim():
    answer = (
        "Developers lacked industry experience [S1]. "
        "Testing occurred late because resources were insufficient [S1]."
    )

    source_text = (
        "The company was established several years ago. "
        "Developers lacked industry experience. "
        "The company operated in South Africa. "
        "Testing occurred late because resources were insufficient. "
        "The company employed several people."
    )

    result = _build_verification_context(
        answer=answer,
        sources=[make_source("S1", source_text)],
        cited_ids={"S1"},
    )

    assert "Developers lacked industry experience." in result
    assert (
        "Testing occurred late because resources were insufficient."
        in result
    )


def test_includes_neighboring_evidence_sentences():
    answer = "Company X employed eight developers [S1]."

    source_text = (
        "The company was established in 2005. "
        "Company X employed eight developers. "
        "The developers worked in software development. "
        "An unrelated discussion covered financial markets."
    )

    result = _build_verification_context(
        answer=answer,
        sources=[make_source("S1", source_text)],
        cited_ids={"S1"},
    )

    assert "Company X employed eight developers." in result
    assert "The company was established in 2005." in result
    assert "The developers worked in software development." in result


def test_excludes_irrelevant_sentences_when_not_neighbors():
    answer = "Developers lacked industry experience [S1]."

    source_text = (
        "Developers lacked industry experience. "
        "The company operated in South Africa. "
        "Financial markets experienced significant changes. "
        "The organization published an annual report. "
        "Unrelated agricultural production increased."
    )

    result = _build_verification_context(
        answer=answer,
        sources=[make_source("S1", source_text)],
        cited_ids={"S1"},
    )

    assert "Developers lacked industry experience." in result
    assert "Financial markets experienced significant changes." not in result
    assert "Unrelated agricultural production increased." not in result


def test_uses_full_source_when_claim_has_no_matching_evidence():
    answer = "Quantum widgets required lunar calibration [S1]."

    source_text = (
        "The company developed software applications. "
        "Employees worked on several projects."
    )

    result = _build_verification_context(
        answer=answer,
        sources=[make_source("S1", source_text)],
        cited_ids={"S1"},
    )

    assert source_text in result


def test_handles_multiple_cited_sources():
    answer = "Developers lacked industry experience [S1, S2]."

    source_1_text = (
        "Developers lacked industry experience. "
        "The company employed eight developers."
    )

    source_2_text = (
        "Industry experience was limited among developers. "
        "The company used a software development process."
    )

    result = _build_verification_context(
        answer=answer,
        sources=[
            make_source("S1", source_1_text),
            make_source("S2", source_2_text),
        ],
        cited_ids={"S1", "S2"},
    )

    assert "[S1]" in result
    assert "[S2]" in result
    assert "Developers lacked industry experience." in result
    assert "Industry experience was limited among developers." in result


def test_ignores_uncited_sources():
    answer = "Developers lacked industry experience [S1]."

    source_1 = make_source(
        "S1",
        "Developers lacked industry experience.",
    )

    source_2 = make_source(
        "S2",
        "Financial markets experienced significant changes.",
    )

    result = _build_verification_context(
        answer=answer,
        sources=[source_1, source_2],
        cited_ids={"S1"},
    )

    assert "[S1]" in result
    assert "[S2]" not in result


def test_returns_empty_context_when_no_sources_are_cited():
    result = _build_verification_context(
        answer="Developers lacked industry experience [S1].",
        sources=[
            make_source(
                "S1",
                "Developers lacked industry experience.",
            )
        ],
        cited_ids=set(),
    )

    assert result == ""

def test_handles_multiple_citation_groups_in_one_sentence():
    answer = (
        "Developers lacked industry experience [S1], "
        "while testing was inadequate [S2]."
    )

    source_1 = make_source(
        "S1",
        "Developers lacked industry experience.",
    )

    source_2 = make_source(
        "S2",
        "Testing was inadequate.",
    )

    result = _build_verification_context(
        answer=answer,
        sources=[source_1, source_2],
        cited_ids={"S1", "S2"},
    )

    assert "[S1]" in result
    assert "[S2]" in result
    assert "Developers lacked industry experience." in result
    assert "Testing was inadequate." in result

def test_preserves_waterfall_evidence_for_overview_answer():
    answer = (
        "The software process was not followed consistently [S2]. "
        "Projects became rushed due to unrealistic deadlines [S2]. "
        "The company used the Waterfall model, with testing "
        "scheduled at the end of the process [S2]."
    )

    source_text = (
        "The software process is defined, but not executed "
        "accordingly in each project. "
        "The reason for not adhering to the defined process "
        "during projects can be attributed to a lack of historical "
        "project data which leads to unachievable and unreasonable "
        "deadlines in current projects. "
        "The project becomes rushed as it falls more and more behind "
        "schedule, which in turn leads to shortcuts being taken "
        "in the process. "
        "The software process used in this company is the Waterfall "
        "model, where the software testing phase follows at the "
        "end of the process. "
        "Due to the rushed and chaotic nature of all software projects "
        "at company X, this phase is mostly ignored."
    )

    result = _build_verification_context(
        answer=answer,
        sources=[make_source("S2", source_text)],
        cited_ids={"S2"},
    )

    assert "The software process used in this company is the Waterfall model" in result


def test_splits_numbered_list_into_individual_claims():
    from app.answer_citations import _answer_claims

    answer = (
        "Company X faced several challenges:\n"
        "1. Lack of testing education [S1].\n"
        "2. Inadequate test environments [S2].\n"
        "3. Weak software development processes [S1, S2]."
    )

    claims = _answer_claims(answer)

    assert len(claims) == 3
    assert "Lack of testing education [S1]." in claims[0]
    assert "Inadequate test environments [S2]." in claims[1]
    assert "Weak software development processes [S1, S2]." in claims[2]

def test_preserves_citations_when_splitting_numbered_list():
    from app.answer_citations import _answer_claims

    answer = (
        "Challenges included:\n"
        "1. Lack of testing education.\n"
        "2. Inadequate test environments [S1, S2]."
    )

    claims = _answer_claims(answer)

    assert len(claims) == 2
    assert "[S1, S2]" not in claims[0]
    assert "[S1, S2]" in claims[1]


def test_keeps_normal_sentences_as_individual_claims():
    from app.answer_citations import _answer_claims

    answer = (
        "Developers lacked industry experience [S1]. "
        "Testing occurred late [S2]."
    )

    claims = _answer_claims(answer)

    assert len(claims) == 2
    assert "[S1]" in claims[0]
    assert "[S2]" in claims[1]

def test_does_not_treat_years_as_numbered_list_items():
    from app.answer_citations import _answer_claims

    answer = (
        "The report was published in 2020. "
        "Company X had eight developers [S1]."
    )

    claims = _answer_claims(answer)

    assert len(claims) == 1
    assert "2020" in claims[0]
    assert "eight developers" in claims[0]

def test_preserves_introductory_sentence_before_numbered_list():
    from app.answer_citations import _answer_claims

    answer = (
        "Company X had serious quality problems [S1]. "
        "The main challenges were:\n"
        "1. Lack of testing education [S2].\n"
        "2. Inadequate test environments [S3]."
    )

    claims = _answer_claims(answer)

    assert len(claims) == 3
    assert "serious quality problems" in claims[0]
    assert "Lack of testing education" in claims[1]
    assert "Inadequate test environments" in claims[2]

def test_splits_inline_numbered_list_into_individual_claims():
    from app.answer_citations import _answer_claims

    answer = (
        "Company X faced challenges in software development "
        "and testing, including: "
        "1. Lack of tertiary testing education, "
        "2. Insufficient test cases, "
        "3. Poor management of test environments, and "
        "4. Weaknesses in the software process used by the company "
        "[S3, S2]."
    )

    claims = _answer_claims(answer)

    assert len(claims) == 4
    assert "Lack of tertiary testing education" in claims[0]
    assert "Insufficient test cases" in claims[1]
    assert "Poor management of test environments" in claims[2]
    assert "Weaknesses in the software process" in claims[3]
    assert "[S3, S2]" in claims[3]