"""Lossless file input for Dynare sources, including legacy comment bytes."""
from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any, Mapping

from ._macro import DynareMacroError, _DECODE_INCLUDE, _TRACE, preprocess_macro as _expand


class _WindowsComments(str):
    """Mark text that must round-trip through the original single-byte encoding."""

    _raw_bytes: bytes | None = None


_CP1252_UNDEFINED = frozenset({0x81, 0x8D, 0x8F, 0x90, 0x9D})


def _decode_cp1252_comment(chunk: bytes) -> str:
    try:
        return chunk.decode("utf-8")
    except UnicodeDecodeError:
        if any(b in _CP1252_UNDEFINED for b in chunk):
            cleaned = bytes(0x3F if b in _CP1252_UNDEFINED else b for b in chunk)
            out = list(cleaned.decode("cp1252"))
            for idx, b in enumerate(chunk):
                if b in _CP1252_UNDEFINED:
                    out[idx] = "\ufffd"
            return "".join(out)
        return chunk.decode("cp1252")


def _is_transpose_prefix(raw: bytes, quote_pos: int) -> bool:
    """Return True if single quote at ``quote_pos`` is a postfix MATLAB transpose."""
    prev = quote_pos - 1
    if prev >= 0 and raw[prev] == 0x2E:  # '.' as in A.'
        prev -= 1
    if prev < 0:
        return False
    b = raw[prev]
    return (
        (0x41 <= b <= 0x5A)  # A-Z
        or (0x61 <= b <= 0x7A)  # a-z
        or (0x30 <= b <= 0x39)  # 0-9
        or b in (0x5F, 0x29, 0x5D, 0x7D)  # _ ) ] }
    )


def _is_line_only_marker(raw: bytes, line_start: int, pos: int, marker: bytes) -> bool:
    """Check whether ``marker`` at ``pos`` is the sole non-whitespace token on its line."""
    if raw[pos : pos + len(marker)] != marker:
        return False
    if any(b not in (0x20, 0x09) for b in raw[line_start:pos]):
        return False
    idx = pos + len(marker)
    n = len(raw)
    while idx < n and raw[idx] not in (0x0A, 0x0D):
        if raw[idx] not in (0x20, 0x09):
            return False
        idx += 1
    return True


def _decode_mod_bytes(raw: bytes) -> str:
    """Byte-level lexical state machine allowing CP1252 strictly inside comments."""
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as error:
        n = len(raw)
        i = 0
        code_start = 0
        line_start = 0
        parts: list[str] = []

        def flush_code(stop: int) -> None:
            if stop > code_start:
                try:
                    parts.append(raw[code_start:stop].decode("utf-8"))
                except UnicodeDecodeError:
                    raise error from None

        if raw.startswith(b"\xef\xbb\xbf"):
            parts.append("\ufeff")
            i = 3
            code_start = 3
            line_start = 3

        while i < n:
            b = raw[i]

            if b == 0x0A:
                i += 1
                line_start = i
                continue
            if b == 0x0D:
                i += 1
                if i < n and raw[i] == 0x0A:
                    i += 1
                line_start = i
                continue

            # MATLAB %{ ... %} block comment (only when %{ is alone on its line)
            if b == 0x25 and i + 1 < n and raw[i + 1] == 0x7B and _is_line_only_marker(raw, line_start, i, b"%{"):
                flush_code(i)
                comment_start = i
                i += 2
                depth = 1
                while i < n and depth > 0:
                    if raw[i] == 0x0A:
                        i += 1
                        line_start = i
                        continue
                    if raw[i] == 0x0D:
                        i += 1
                        if i < n and raw[i] == 0x0A:
                            i += 1
                        line_start = i
                        continue
                    if raw[i] == 0x25 and i + 1 < n and raw[i + 1] == 0x7B and _is_line_only_marker(raw, line_start, i, b"%{"):
                        depth += 1
                        i += 2
                        continue
                    if raw[i] == 0x25 and i + 1 < n and raw[i + 1] == 0x7D and _is_line_only_marker(raw, line_start, i, b"%}"):
                        depth -= 1
                        i += 2
                        continue
                    i += 1
                parts.append(_decode_cp1252_comment(raw[comment_start:i]))
                code_start = i
                continue

            # Line comment: % or //
            if b == 0x25 or (b == 0x2F and i + 1 < n and raw[i + 1] == 0x2F):
                flush_code(i)
                comment_start = i
                while i < n and raw[i] not in (0x0A, 0x0D):
                    i += 1
                parts.append(_decode_cp1252_comment(raw[comment_start:i]))
                code_start = i
                continue

            # C-style block comment: /* ... */
            if b == 0x2F and i + 1 < n and raw[i + 1] == 0x2A:
                flush_code(i)
                comment_start = i
                i += 2
                while i < n and not (raw[i] == 0x2A and i + 1 < n and raw[i + 1] == 0x2F):
                    if raw[i] == 0x0A:
                        line_start = i + 1
                    elif raw[i] == 0x0D:
                        line_start = i + 2 if (i + 1 < n and raw[i + 1] == 0x0A) else i + 1
                    i += 1
                if i < n:
                    i += 2
                parts.append(_decode_cp1252_comment(raw[comment_start:i]))
                code_start = i
                continue

            # Single-quoted string literal vs postfix transpose
            if b == 0x27:
                if _is_transpose_prefix(raw, i):
                    i += 1
                    continue
                i += 1
                while i < n and raw[i] not in (0x0A, 0x0D):
                    c = raw[i]
                    if c == 0x5C and i + 1 < n and raw[i + 1] not in (0x0A, 0x0D):
                        i += 2
                        continue
                    if c == 0x27:
                        if i + 1 < n and raw[i + 1] == 0x27:
                            i += 2
                            continue
                        i += 1
                        break
                    i += 1
                flush_code(i)
                code_start = i
                continue

            # Double-quoted string literal
            if b == 0x22:
                i += 1
                while i < n and raw[i] not in (0x0A, 0x0D):
                    c = raw[i]
                    if c == 0x5C and i + 1 < n and raw[i + 1] not in (0x0A, 0x0D):
                        i += 2
                        continue
                    if c == 0x22:
                        if i + 1 < n and raw[i + 1] == 0x22:
                            i += 2
                            continue
                        i += 1
                        break
                    i += 1
                flush_code(i)
                code_start = i
                continue

            i += 1

        flush_code(n)
        result = _WindowsComments("".join(parts))
        result._raw_bytes = raw
        return result


def source_bytes(text: str) -> bytes:
    if isinstance(text, _WindowsComments) and text._raw_bytes is not None:
        return text._raw_bytes
    return text.encode("cp1252" if isinstance(text, _WindowsComments) else "utf-8")


def source_hash(text: str) -> str:
    return sha256(source_bytes(text)).hexdigest()


def decode_mod(raw: bytes) -> str:
    """Prefer UTF-8. Permit Windows-1252 only in comments with UTF-8 code.

    Do not infer the encoding of identifiers, quoted labels, paths or host code.
    A quote- and transpose-aware byte scanner distinguishes comments from strings.
    Decode before normalizing newlines so the hash still covers the exact file.
    """
    return _decode_mod_bytes(raw)


def preprocess_macro(text: str, base_dir: Path | str | None = None, *,
                     defines: Mapping[str, int | float | bool] | None = None) -> str:
    """Apply the same file decoding to nested includes as to the root model."""
    token = _DECODE_INCLUDE.set(decode_mod)
    try:
        return _expand(text, base_dir=base_dir, defines=defines)
    finally:
        _DECODE_INCLUDE.reset(token)


@dataclass
class _MacroTrace:
    """Inspection-only bounded expansion and original-source provenance."""
    root: str
    limit: int = 100_000
    max_bytes: int = 2_000_000
    steps: int = 0
    offset: int = 0
    sources: dict[str, str] = field(default_factory=dict)
    spans: list[dict[str, Any]] = field(default_factory=list)

    def hashes(self) -> dict[str, str]:
        return {k: source_hash(v) for k, v in sorted(self.sources.items())}

    def charge(self, amount: int = 1) -> None:
        self.steps += max(amount, 1)
        if self.steps > self.limit:
            raise DynareMacroError("Inspection macro expansion resource limit exceeded")

    def source(self, name: str, text: str) -> None:
        existing_size = sum(len(source_bytes(value)) for key, value in self.sources.items() if key != name)
        if existing_size + len(source_bytes(text)) > self.max_bytes:
            raise DynareMacroError("Inspection cumulative source size limit exceeded")
        self.sources[name] = text

    def emit(self, original: str, expanded: str, line: int, stack: list[Path]) -> None:
        self.charge()
        if self.offset + len(expanded) > self.max_bytes:
            raise DynareMacroError("Inspection expanded source size limit exceeded")
        self.spans.append(dict(start=self.offset, end=self.offset + len(expanded),
            source=str(stack[-1]) if stack else self.root, line=line,
            exact_columns=original == expanded,
            include_chain=[self.root] + [str(p) for p in stack],
            expansion_instance=len(self.spans)))
        self.offset += len(expanded)


def _preprocess_with_provenance(text: str, *, source: str, base_dir: Path,
                                limit: int = 100_000,
                                defines: Mapping[str, int | float | bool] | None = None,
                                ) -> tuple[str, _MacroTrace]:
    trace = _MacroTrace(source, limit=limit)
    trace.source(source, text)
    token = _TRACE.set(trace)
    try:
        # The trace retains the exact original source bytes,
        # while tokenization uses the universal-newline form of file input.
        expanded = preprocess_macro(text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n"),
                                    base_dir=base_dir, defines=defines)
        return expanded, trace
    except Exception as exc:
        # Preserve already read source hashes and include provenance on failure.
        setattr(exc, "macro_trace", trace)
        raise
    finally:
        _TRACE.reset(token)
