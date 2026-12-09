import logging


logger = logging.getLogger(__name__)


def _log_ollama_metrics(response, stage: str) -> None:
    """Log Ollama's internal performance measurements."""

    def get_metric(name):
        value = getattr(response, name, None)

        if value is None and isinstance(response, dict):
            value = response.get(name)

        return value

    prompt_count = get_metric("prompt_eval_count")
    prompt_duration = get_metric("prompt_eval_duration")

    output_count = get_metric("eval_count")
    output_duration = get_metric("eval_duration")

    total_duration = get_metric("total_duration")
    load_duration = get_metric("load_duration")

    done_reason = get_metric("done_reason")

    logger.info(
        "%s | Ollama metrics | "
        "Prompt tokens: %s | Output tokens: %s | "
        "Finish reason: %s",
        stage,
        prompt_count,
        output_count,
        done_reason,
    )

    if isinstance(prompt_duration, (int, float)) and prompt_duration > 0:
        prompt_seconds = prompt_duration / 1_000_000_000

        prompt_rate = (
            prompt_count / prompt_seconds
            if isinstance(prompt_count, (int, float))
            else 0
        )

        logger.info(
            "%s | Prompt evaluation: %.2f seconds | "
            "Prompt rate: %.2f tokens/second",
            stage,
            prompt_seconds,
            prompt_rate,
        )

    if isinstance(output_duration, (int, float)) and output_duration > 0:
        output_seconds = output_duration / 1_000_000_000

        output_rate = (
            output_count / output_seconds
            if isinstance(output_count, (int, float))
            else 0
        )

        logger.info(
            "%s | Token generation: %.2f seconds | "
            "Generation rate: %.2f tokens/second",
            stage,
            output_seconds,
            output_rate,
        )

    if isinstance(load_duration, (int, float)) and load_duration > 0:
        logger.info(
            "%s | Model loading: %.2f seconds",
            stage,
            load_duration / 1_000_000_000,
        )

    if isinstance(total_duration, (int, float)) and total_duration > 0:
        logger.info(
            "%s | Ollama total duration: %.2f seconds",
            stage,
            total_duration / 1_000_000_000,
        )

    if done_reason == "length":
        logger.warning(
            "%s | WARNING: Model reached the maximum output token limit. "
            "The generated response may be incomplete.",
            stage,
        )
