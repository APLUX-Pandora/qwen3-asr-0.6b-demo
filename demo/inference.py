# SPDX-License-Identifier: Apache-2.0
"""Web adaptation of pandora_qwen3_asr.ASRModel with pure model-inference timing."""
from __future__ import annotations

import os
import time
from collections.abc import Sequence
from dataclasses import dataclass

from pandora_qwen3_asr import SUPPORTED_LANGUAGES

_SUPPORTED_LANG_MAP: dict[str, str] = {lang.lower(): lang for lang in SUPPORTED_LANGUAGES}


@dataclass(frozen=True)
class Recognition:
    text: str
    language: str
    duration_s: float
    finish_reason: str
    compute_s: float

    @property
    def is_complete(self) -> bool:
        return self.finish_reason == "stop"


def normalize_language(language: str | None) -> str | None:
    """Normalize a requested language name; None / '' / 'auto' means automatic detection."""
    if language is None:
        return None
    if not isinstance(language, str):
        raise ValueError("language must be a string or null")
    stripped = language.strip()
    if not stripped or stripped.lower() == "auto":
        return None
    canonical = _SUPPORTED_LANG_MAP.get(stripped.lower())
    if canonical is None:
        raise ValueError(
            f"Unsupported language {language!r}. Choose Auto or one of the supported languages."
        )
    return canonical


def recognize(
    model,
    audio,
    *,
    language: str | None = None,
    prompt: str | None = None,
    max_new_tokens: int = 256,
) -> Recognition:
    """Run single-clip ASR inference and measure pure model inference time."""
    norm_lang = normalize_language(language)
    kwargs: dict[str, object] = {} if isinstance(audio, (str, os.PathLike)) else {"sample_rate": 16000}
    if norm_lang is not None:
        kwargs["language"] = norm_lang
    if prompt:
        kwargs["prompt"] = prompt
    t0 = time.monotonic()
    result = model.transcribe(audio, max_new_tokens=max_new_tokens, **kwargs)
    compute_s = time.monotonic() - t0
    return Recognition(
        text=result.text,
        language=getattr(result, "language", "") or "",
        duration_s=float(getattr(result, "duration_s", 0.0) or 0.0),
        finish_reason=getattr(result, "finish_reason", "stop") or "stop",
        compute_s=compute_s,
    )


def recognize_batch(
    model,
    audios: Sequence,
    *,
    sample_rate: int = 16000,
    language: str | None = None,
    prompt: str | None = None,
    max_new_tokens: int = 256,
):
    """Run sequential batch ASR inference (1-8 clips) and measure pure model inference time."""
    norm_lang = normalize_language(language)
    kwargs: dict[str, object] = {"sample_rate": sample_rate, "max_new_tokens": max_new_tokens}
    if norm_lang is not None:
        kwargs["language"] = norm_lang
    if prompt:
        kwargs["prompt"] = prompt
    t0 = time.monotonic()
    results = model.transcribe_batch(list(audios), **kwargs)
    compute_s = time.monotonic() - t0
    return results, compute_s
