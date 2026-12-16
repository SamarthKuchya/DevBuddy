import json
import re
from typing import Type, TypeVar
from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

_VALUE_TAG_RE = re.compile(r"</?value#[^>]*>\s*")
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _clean_text_artifacts(text: str) -> str:
    """Remove reasoning blocks and proxy/model tag artifacts from text."""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _VALUE_TAG_RE.sub("", cleaned)
    return cleaned.strip()


def _sanitize_model_strings(obj):
    """Recursively strip <value#...> artifacts from strings inside a Pydantic model."""
    if isinstance(obj, str):
        return _VALUE_TAG_RE.sub("", obj).strip()
    if isinstance(obj, list):
        return [_sanitize_model_strings(item) for item in obj]
    if isinstance(obj, dict):
        return {k: _sanitize_model_strings(v) for k, v in obj.items()}
    if isinstance(obj, BaseModel):
        updates = {}
        for name in obj.__class__.model_fields:
            val = getattr(obj, name)
            sanitized = _sanitize_model_strings(val)
            if sanitized != val:
                updates[name] = sanitized
        return obj.model_copy(update=updates) if updates else obj
    return obj


def _extract_json_object(raw_text: str) -> dict:
    """Extract and parse the first valid JSON object from raw LLM output."""
    text = _clean_text_artifacts(raw_text)

    # Prefer content inside ```json ... ``` fences if present
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(text):
        if ch == "{":
            try:
                parsed, _ = decoder.raw_decode(text, idx)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue

    raise ValueError(f"No valid JSON object found in model output: {text[:300]}")


def _message_text(response) -> str:
    """Extract plain text from a LangChain AIMessage or raw string."""
    content = getattr(response, "content", response)
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(item["text"])
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def invoke_structured(
    llm,
    schema: Type[T],
    prompt: str,
    max_retries: int = 2,
) -> T:
    """
    Guarantee a validated Pydantic model output across any LLM provider/model.

    1. Tries native structured output (`json_schema` strict, then default `with_structured_output`).
    2. Falls back to raw JSON prompting + robust extraction + Pydantic validation.
    3. Retries with explicit validation-error feedback if the model outputs malformed JSON.
    """
    # Tier 1: Native structured output (fast path when supported)
    for structured_kwargs in (
        {"method": "json_schema", "strict": True},
        {},
    ):
        try:
            structured_llm = llm.with_structured_output(schema, **structured_kwargs)
            result = structured_llm.invoke(prompt)
            if isinstance(result, schema):
                return _sanitize_model_strings(result)
            if isinstance(result, dict):
                return _sanitize_model_strings(schema.model_validate(result))
        except Exception:
            continue

    # Tier 2 & 3: Universal JSON prompt + extraction + repair loop
    schema_json = json.dumps(schema.model_json_schema(), indent=2)
    current_prompt = (
        f"{prompt}\n\n"
        f"IMPORTANT: Respond with ONLY a valid JSON object matching this JSON Schema "
        f"(no markdown, no explanation, no code fences):\n{schema_json}"
    )

    last_error = None
    for _ in range(max_retries + 1):
        raw_response = llm.invoke(current_prompt)
        raw_text = _message_text(raw_response)
        try:
            data = _extract_json_object(raw_text)
            validated = schema.model_validate(data)
            return _sanitize_model_strings(validated)
        except (ValueError, json.JSONDecodeError, ValidationError) as exc:
            last_error = exc
            current_prompt = (
                f"Your previous response could not be parsed as valid JSON matching the required schema.\n"
                f"Error: {exc}\n\n"
                f"Previous output:\n{raw_text[:1500]}\n\n"
                f"Return ONLY a valid JSON object matching this schema:\n{schema_json}"
            )

    raise ValueError(
        f"Failed to obtain valid {schema.__name__} structured output after {max_retries + 1} attempts: {last_error}"
    )
