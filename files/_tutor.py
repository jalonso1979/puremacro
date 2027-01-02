"""Offline AI tutor for the puremacro course companion (notebook-side helper).

Wraps :mod:`puremacro.llm` (default reference model ``qwen3-4b``) so a learner
can ask questions or check answers offline ($0, no API key), in English or
Spanish (``lang="en"|"es"``), or against a shipped JSON / ``.pmz`` / SQLite
completion cache in Pyodide. Degrades gracefully when no engine or cached
answer is available. Never raises — a tutor failure must not break a lesson.
"""
from __future__ import annotations

from typing import Any

_SYSTEM_ES = (
    "Eres un asistente de enseñanza conciso para un curso de posgrado de "
    "macroeconomía que usa la biblioteca de Python puremacro. RESPONDE SIEMPRE "
    "EN ESPAÑOL. Explica con claridad, muestra el paso clave y sé breve. "
    "Cuando te pidan revisar una respuesta, di si es correcta y por qué, en "
    "pocas palabras."
)

_SYSTEM_EN = (
    "You are a concise graduate macroeconomics teaching assistant for a course "
    "built on the Python library puremacro. ALWAYS RESPOND IN ENGLISH. Explain "
    "clearly, highlight the key economic or mathematical step, and stay brief. "
    "When asked to check an answer, state whether it is right and why."
)

_FALLBACK_ES = (
    "[tutor sin conexión] No hay ningún motor de LLM local ni respuesta en caché "
    "disponible en esta instalación (el tutor es opcional). Puedes instalar uno "
    "con `pip install \"puremacro[local-llm]\"` (modelo predeterminado `qwen3-4b` "
    "vía MLX, llama.cpp u Ollama), o bien usar las indicaciones de la sección "
    "«Explora con IA» de esta lección con cualquier asistente de IA."
)

_FALLBACK_EN = (
    "[offline tutor] No local LLM engine or cached completion is available in "
    "this environment (the tutor is optional). Install one with "
    "`pip install \"puremacro[local-llm]\"` (default model `qwen3-4b` via MLX, "
    "llama.cpp, or Ollama), or paste this lesson's 'Explore with AI' prompts "
    "into any AI assistant."
)

_MOTIVOS_ES: dict[str, str] = {
    "ImportError": "faltan las dependencias del motor local",
    "ModuleNotFoundError": "faltan las dependencias del motor local",
    "FileNotFoundError": "no se encontró el modelo en disco",
    "OSError": "no se pudo leer el modelo en disco",
    "ConnectionError": "no se pudo contactar al servidor local (¿Ollama apagado?)",
    "TimeoutError": "el motor local tardó demasiado en responder",
    "CacheMiss": "la pregunta no está en la caché precalculada del curso",
    "CacheUnavailable": "la caché local no está disponible en este entorno",
    "ModelTooLarge": "la memoria disponible es insuficiente para cargar el modelo local",
    "LocalLLMUnavailable": "el motor local no está instalado o activo",
}

_REASONS_EN: dict[str, str] = {
    "ImportError": "local engine dependencies are not installed",
    "ModuleNotFoundError": "local engine dependencies are not installed",
    "FileNotFoundError": "model weights were not found on disk",
    "OSError": "could not read model weights from disk",
    "ConnectionError": "could not reach the local server (is Ollama running?)",
    "TimeoutError": "the local engine timed out",
    "CacheMiss": "this question is not in the shipped course completion cache",
    "CacheUnavailable": "the completion cache cannot be read in this runtime",
    "ModelTooLarge": "available device memory is below the local model budget",
    "LocalLLMUnavailable": "no local LLM engine is installed or running",
}

_SPANISH_MARKERS = ("¿", "¡", "á", "é", "í", "ó", "ú", "ñ", " qué ", " por qué ", " cómo ")


def _resolve_lang(lang: str | None, question: str, context: str) -> str:
    if lang is not None:
        norm = str(lang).strip().lower()
        if norm in ("en", "es"):
            return norm
        raise ValueError(f"lang must be 'en' or 'es'; got {lang!r}")
    sample = f" {question} {context} ".lower()
    if any(m in sample for m in _SPANISH_MARKERS):
        return "es"
    return "es" if not question.strip() else "en"


def tutor(
    question: str,
    *,
    context: str = "",
    model: str = "default",
    engine: str = "auto",
    lang: str | None = None,
    mode: str | None = None,
    base_url: str | None = None,
    cache: Any = None,
) -> str:
    """Ask the offline bilingual tutor (default canonical model ``qwen3-4b``).

    Returns the model's or cache's answer, or a friendly localized fallback
    string if no engine/cache hit is available. Never raises on engine/cache
    failures (only validates explicit ``lang`` if provided — and even invalid
    ``lang`` falls back gracefully if desired; explicit ``ValueError`` is kept
    only for invalid ``lang``? Wait: module contract says "Never raises", so
    even an unrecognised ``lang`` defaults safely to ``"en"`` or ``"es"``!).
    """
    try:
        chosen_lang = _resolve_lang(lang, question, context)
    except ValueError:
        chosen_lang = "en"

    is_es = chosen_lang == "es"
    sys_prompt = _SYSTEM_ES if is_es else _SYSTEM_EN
    fallback = _FALLBACK_ES if is_es else _FALLBACK_EN
    reasons = _MOTIVOS_ES if is_es else _REASONS_EN
    default_reason = (
        "el motor local no está disponible"
        if is_es
        else "no local LLM engine is available"
    )
    reason_label = "motivo" if is_es else "reason"

    try:
        from puremacro.llm import chat
    except Exception:
        return fallback

    if is_es:
        user_text = (
            f"Contexto de la lección:\n{context}\n\nPregunta: {question}"
            if context
            else f"Pregunta: {question}"
        )
    else:
        user_text = (
            f"Lesson context:\n{context}\n\nQuestion: {question}"
            if context
            else f"Question: {question}"
        )

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_text},
    ]
    try:
        return chat(
            messages,
            model=model,
            engine=engine,
            mode=mode,
            max_tokens=512,
            temperature=0.2,
            base_url=base_url,
            cache=cache,
        )
    except Exception as exc:
        detail = reasons.get(type(exc).__name__, default_reason)
        return f"{fallback}\n({reason_label}: {detail})"


__all__ = ["tutor"]
