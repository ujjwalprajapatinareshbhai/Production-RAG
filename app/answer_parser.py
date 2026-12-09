import json
import logging
import re


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------
# JSON parsing
# ---------------------------------------------------------------------

def _parse_json(content: str) -> dict:
    """Parse a JSON object, including JSON embedded in Markdown fences."""

    if not isinstance(content, str) or not content.strip():
        logger.error("Ollama returned empty or non-text content.")
        raise ValueError("Ollama returned empty or non-text content.")

    content = content.strip()

    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        result = None

    if isinstance(result, dict):
        return result

    fenced_pattern = re.compile(
        r"```(?:json)?\s*(.*?)```",
        re.IGNORECASE | re.DOTALL,
    )

    for match in fenced_pattern.finditer(content):
        candidate = match.group(1).strip()

        try:
            result = json.loads(candidate)
        except json.JSONDecodeError:
            continue

        if isinstance(result, dict):
            logger.info(
                "Extracted a JSON object from a Markdown code fence."
            )
            return result

    logger.error(
        "Ollama response did not contain a valid JSON object. "
        "Response length: %d characters.",
        len(content),
    )

    raise ValueError("Ollama returned invalid JSON.")


# ---------------------------------------------------------------------
# Generated answer normalization
# ---------------------------------------------------------------------

def _normalize_generated_answer(content: str) -> dict:
    """
    Normalize Ollama output.

    Handles:
    1. Valid JSON responses.
    2. JSON inside Markdown code fences.
    3. Nested JSON responses.
    4. Truncated JSON responses.
    5. Plain-text fallback responses.

    Valid JSON values that are not JSON objects, such as [] and null,
    are preserved through the plain-text fallback for compatibility
    with the existing tests.
    """

    if not isinstance(content, str) or not content.strip():
        raise ValueError("Ollama returned empty or non-text content.")

    content = content.strip()

    # ---------------------------------------------------------
    # 1. Try parsing valid JSON.
    # ---------------------------------------------------------

    try:
        result = _parse_json(content)

        answer = result.get("answer")

        # Handle nested JSON inside the answer field.
        if isinstance(answer, str):
            nested_pattern = re.compile(
                r"```(?:json)?\s*(\{.*?\})\s*```",
                re.IGNORECASE | re.DOTALL,
            )

            for match in nested_pattern.finditer(answer):
                try:
                    nested = json.loads(match.group(1))
                except json.JSONDecodeError:
                    continue

                if (
                    isinstance(nested, dict)
                    and isinstance(nested.get("answer"), str)
                    and nested["answer"].strip()
                    and isinstance(
                        nested.get("insufficient_evidence"),
                        bool,
                    )
                ):
                    logger.info(
                        "Detected nested answer JSON; "
                        "using its structured answer fields."
                    )

                    return {
                        "answer": nested["answer"].strip(),
                        "insufficient_evidence": (
                            nested["insufficient_evidence"]
                        ),
                    }

        return result

    except ValueError:
        pass

    # ---------------------------------------------------------
    # 2. Attempt to recover an answer from truncated JSON.
    # ---------------------------------------------------------

    answer_match = re.search(
        r'"answer"\s*:\s*"(.*)',
        content,
        re.DOTALL,
    )

    if answer_match:
        raw_answer = answer_match.group(1).strip()

        if raw_answer.endswith('"'):
            raw_answer = raw_answer[:-1]

        recovered_answer = None

        # Recover the longest valid escaped JSON string.
        for end in range(len(raw_answer), -1, -1):
            candidate = raw_answer[:end]

            try:
                recovered_answer = json.loads(
                    '"' + candidate + '"'
                )
                break

            except json.JSONDecodeError:
                continue

        if isinstance(recovered_answer, str):
            recovered_answer = recovered_answer.strip()

            # Retain complete sentences only.
            complete_sentences = re.findall(
                r".+?[.!?](?=\s|$)",
                recovered_answer,
                re.DOTALL,
            )

            recovered_answer = " ".join(
                sentence.strip()
                for sentence in complete_sentences
            )

            if recovered_answer:
                logger.warning(
                    "Recovered complete answer sentences "
                    "from truncated JSON output."
                )

                return {
                    "answer": recovered_answer,
                    "insufficient_evidence": False,
                }

    # ---------------------------------------------------------
    # 3. Handle insufficient-evidence plain-text responses.
    # ---------------------------------------------------------

    answer = content.strip()

    if (
        "insufficient evidence" in answer.lower()
        or "could not find sufficient evidence" in answer.lower()
    ):
        return {
            "answer": answer,
            "insufficient_evidence": True,
        }

    # ---------------------------------------------------------
    # 4. Preserve plain-text fallback.
    # ---------------------------------------------------------

    # Do not reject valid JSON arrays, null, or other non-object
    # JSON values here. Existing tests expect the original content
    # to be preserved as plain text.

    logger.warning(
        "Ollama returned plain text or non-object JSON instead "
        "of an answer JSON object. Using plain-text fallback."
    )

    return {
        "answer": answer,
        "insufficient_evidence": False,
    }