"""Deterministic JSON-schema extraction and validation for :mod:`puremacro.llm`.

Provides :func:`extract_structured`, :func:`validate_json_schema`, and
:func:`parse_json_output` using 100% Python standard-library primitives so
``import puremacro.llm`` remains zero-dependency and Pyodide-native.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import re
from typing import Any

from .cache import CacheMiss, CompletionCache
from .engines import strip_thinking

__all__ = [
    "StructuredExtractionError",
    "extract_structured",
    "parse_json_output",
    "validate_json_schema",
]

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


class StructuredExtractionError(ValueError):
    """Raised when an LLM output fails JSON parsing or JSON-schema validation after retries."""

    def __init__(
        self,
        message: str,
        *,
        raw_output: str = "",
        attempts: int = 1,
        validation_errors: Sequence[str] = (),
    ) -> None:
        super().__init__(message)
        self.raw_output = raw_output
        self.attempts = int(attempts)
        self.validation_errors: tuple[str, ...] = tuple(validation_errors)


def _reject_nonfinite_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant {token!r} is not permitted")


def _extract_balanced_json(text: str) -> str | None:
    """Locate the first balanced top-level ``{...}`` or ``[...]`` span in ``text``."""
    start = -1
    opener = ""
    closer = ""
    for i, ch in enumerate(text):
        if ch == "{":
            start, opener, closer = i, "{", "}"
            break
        if ch == "[":
            start, opener, closer = i, "[", "]"
            break
    if start < 0:
        return None

    depth = 0
    in_str = False
    esc = False
    for j in range(start, len(text)):
        ch = text[j]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start : j + 1]
    return None


def parse_json_output(raw: str) -> Any:
    """Parse strict RFC 8259 JSON from model output, stripping thinking/code fences."""
    cleaned = strip_thinking(str(raw or "")).strip()
    if not cleaned:
        raise ValueError("Model returned empty output; expected JSON")

    candidates: list[str] = [cleaned]
    for match in _FENCE_RE.finditer(cleaned):
        fenced = match.group(1).strip()
        if fenced:
            candidates.append(fenced)
    balanced = _extract_balanced_json(cleaned)
    if balanced and balanced not in candidates:
        candidates.append(balanced)

    last_err: Exception | None = None
    for cand in candidates:
        try:
            return json.loads(cand, parse_constant=_reject_nonfinite_constant)
        except Exception as exc:
            last_err = exc
    raise ValueError(f"Could not parse valid JSON from output: {last_err}")


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    raise ValueError(f"Unsupported JSON Schema type {expected!r}")


def validate_json_schema(
    instance: Any,
    schema: Mapping[str, Any],
    *,
    strict: bool = True,
    path: str = "$",
) -> list[str]:
    """Validate ``instance`` against a JSON Schema mapping; return a list of errors."""
    if not isinstance(schema, Mapping):
        raise ValueError(f"schema at {path} must be a mapping, got {type(schema).__name__}")

    errors: list[str] = []

    if "anyOf" in schema:
        subschemas = schema["anyOf"]
        if not isinstance(subschemas, Sequence) or not subschemas:
            raise ValueError(f"{path}.anyOf must be a non-empty sequence")
        if not any(
            not validate_json_schema(instance, sub, strict=strict, path=path)
            for sub in subschemas
        ):
            errors.append(f"{path}: value does not satisfy any branch of 'anyOf'")
            return errors

    if "oneOf" in schema:
        subschemas = schema["oneOf"]
        if not isinstance(subschemas, Sequence) or not subschemas:
            raise ValueError(f"{path}.oneOf must be a non-empty sequence")
        matches = sum(
            1
            for sub in subschemas
            if not validate_json_schema(instance, sub, strict=strict, path=path)
        )
        if matches != 1:
            errors.append(f"{path}: value matched {matches} branches of 'oneOf' (expected 1)")
            return errors

    if "type" in schema:
        expected_type = schema["type"]
        allowed = (
            [str(t) for t in expected_type]
            if isinstance(expected_type, (list, tuple))
            else [str(expected_type)]
        )
        if not any(_matches_type(instance, t) for t in allowed):
            errors.append(
                f"{path}: expected type {expected_type!r}, got {type(instance).__name__} ({instance!r})"
            )
            return errors

    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")

    if "enum" in schema:
        enum_vals = schema["enum"]
        if not isinstance(enum_vals, Sequence):
            raise ValueError(f"{path}.enum must be a sequence")
        # Ensure bool/int are not conflated (True == 1 in Python)
        matched_enum = any(
            instance == ev and type(instance) is type(ev)
            if isinstance(instance, bool) or isinstance(ev, bool)
            else instance == ev
            for ev in enum_vals
        )
        if not matched_enum:
            errors.append(f"{path}: {instance!r} is not one of enum {list(enum_vals)!r}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        num = float(instance)
        if "minimum" in schema and num < float(schema["minimum"]):
            errors.append(f"{path}: {num} < minimum {schema['minimum']}")
        if "maximum" in schema and num > float(schema["maximum"]):
            errors.append(f"{path}: {num} > maximum {schema['maximum']}")
        if "exclusiveMinimum" in schema and num <= float(schema["exclusiveMinimum"]):
            errors.append(f"{path}: {num} <= exclusiveMinimum {schema['exclusiveMinimum']}")
        if "exclusiveMaximum" in schema and num >= float(schema["exclusiveMaximum"]):
            errors.append(f"{path}: {num} >= exclusiveMaximum {schema['exclusiveMaximum']}")

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < int(schema["minLength"]):
            errors.append(f"{path}: length {len(instance)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(instance) > int(schema["maxLength"]):
            errors.append(f"{path}: length {len(instance)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and re.search(str(schema["pattern"]), instance) is None:
            errors.append(f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < int(schema["minItems"]):
            errors.append(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
        if "maxItems" in schema and len(instance) > int(schema["maxItems"]):
            errors.append(f"{path}: array length {len(instance)} > maxItems {schema['maxItems']}")
        if schema.get("uniqueItems"):
            serialized = [json.dumps(x, sort_keys=True, default=str) for x in instance]
            if len(set(serialized)) != len(serialized):
                errors.append(f"{path}: array items are not unique")
        if "items" in schema and isinstance(schema["items"], Mapping):
            item_schema = schema["items"]
            for idx, elem in enumerate(instance):
                errors.extend(
                    validate_json_schema(elem, item_schema, strict=strict, path=f"{path}[{idx}]")
                )

    if isinstance(instance, dict):
        props = schema.get("properties")
        prop_map: Mapping[str, Any] = props if isinstance(props, Mapping) else {}
        req = schema.get("required", ())
        if isinstance(req, Sequence) and not isinstance(req, (str, bytes)):
            for key in req:
                if key not in instance:
                    errors.append(f"{path}: missing required property {key!r}")
        for key, val in instance.items():
            if key in prop_map and isinstance(prop_map[key], Mapping):
                errors.extend(
                    validate_json_schema(
                        val, prop_map[key], strict=strict, path=f"{path}.{key}",
                    )
                )
            else:
                addl = schema.get("additionalProperties", not strict if prop_map else True)
                if addl is False:
                    errors.append(f"{path}: unexpected additional property {key!r}")
                elif isinstance(addl, Mapping):
                    errors.extend(
                        validate_json_schema(val, addl, strict=strict, path=f"{path}.{key}")
                    )

    return errors


def _build_structured_system(schema: Mapping[str, Any], user_system: str | None) -> str:
    compact_schema = json.dumps(schema, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    directive = (
        "Respond ONLY with valid JSON conforming strictly to this JSON Schema "
        f"(no markdown prose, no extra keys): {compact_schema}"
    )
    return f"{user_system}\n\n{directive}" if user_system else directive


def extract_structured(
    prompt: str,
    schema: Mapping[str, Any],
    *,
    model: str = "default",
    engine: str = "auto",
    mode: str | None = None,
    system: str | None = None,
    max_tokens: int = 512,
    temperature: float = 0.0,
    max_retries: int = 2,
    strict: bool = True,
    timeout: float = 120.0,
    base_url: str | None = None,
    cache: CompletionCache | str | Path | Sequence[str | Path] | None = None,
) -> Any:
    """Extract a JSON-schema-validated value from ``prompt`` with retry/parse guards.

    Parameters
    ----------
    prompt : str
        Source text or extraction instruction.
    schema : Mapping[str, Any]
        JSON Schema specification (must be a non-empty mapping).
    max_retries : int, default 2
        Number of self-correction repair attempts after an initial parse or
        schema-validation failure (total attempts = ``1 + max_retries``).
    strict : bool, default True
        When ``True``, object schemas declaring ``properties`` reject undeclared
        keys unless ``additionalProperties`` is explicitly allowed.

    Returns
    -------
    Any
        Parsed Python value guaranteed to satisfy ``schema``.

    Raises
    ------
    StructuredExtractionError
        When output fails JSON parsing or schema validation across all attempts.
    """
    if not isinstance(schema, Mapping) or len(schema) == 0:
        raise ValueError("schema must be a non-empty JSON Schema mapping")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError(f"max_retries must be an integer >= 0; got {max_retries!r}")

    # Import through the package facade at call time so monkeypatches on
    # puremacro.llm.engines / models / complete work identically to chat().
    import puremacro.llm as _llm

    effective_mode = _llm.current_mode(mode)
    full_system = _build_structured_system(schema, system)
    current_prompt = prompt
    last_raw = ""
    last_errors: list[str] = []
    total_attempts = 1 + max_retries

    for attempt in range(1, total_attempts + 1):
        try:
            raw = _llm.complete(
                current_prompt,
                model=model,
                engine=engine,
                mode=effective_mode,
                system=full_system,
                max_tokens=max_tokens,
                temperature=temperature,
                json_mode=True,
                timeout=timeout,
                base_url=base_url,
                cache=cache,
            )
        except CacheMiss:
            if attempt == 1:
                raise
            # A retry repair prompt missed in cache-only mode: surface the first
            # attempt's validation failure rather than masking it as a CacheMiss.
            break

        last_raw = raw
        try:
            parsed = parse_json_output(raw)
        except ValueError as exc:
            last_errors = [str(exc)]
        else:
            val_errors = validate_json_schema(parsed, schema, strict=strict)
            if not val_errors:
                return parsed
            last_errors = val_errors

        if attempt < total_attempts:
            err_summary = "; ".join(last_errors[:5])
            current_prompt = (
                f"{prompt}\n\n"
                f"[Schema Validation Repair — Attempt {attempt + 1}/{total_attempts}]\n"
                f"Your previous response was invalid ({err_summary}). "
                f"Previous output: {raw[:400]!r}\n"
                "Return ONLY a valid JSON payload matching the required schema."
            )

    raise StructuredExtractionError(
        f"Structured extraction failed after {min(attempt, total_attempts)} attempt(s): "
        + "; ".join(last_errors),
        raw_output=last_raw,
        attempts=min(attempt, total_attempts),
        validation_errors=last_errors,
    )
