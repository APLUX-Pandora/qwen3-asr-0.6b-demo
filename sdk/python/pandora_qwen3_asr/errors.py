# SPDX-License-Identifier: Apache-2.0
"""Exception hierarchy for pandora_qwen3_asr."""


class ASRError(Exception):
    """Base error raised by the Qwen3-ASR SDK."""


class InputError(ASRError, ValueError):
    """Raised when input audio, model files, language, prompt, or options are invalid."""


InvalidInputError = InputError


class UnsupportedFeatureError(ASRError):
    """Raised when a caller requests a feature not supported by Qwen3-ASR."""


class ModelLoadError(ASRError):
    """Raised when the PNPU runtime or authorization fails while loading a model."""


class BackendError(ASRError):
    """Raised when the PNPU backend fails during inference."""


class ClosedModelError(ASRError):
    """Raised when calling an operation on a closed ASRModel."""


__all__ = [
    "ASRError",
    "BackendError",
    "ClosedModelError",
    "InputError",
    "InvalidInputError",
    "ModelLoadError",
    "UnsupportedFeatureError",
]
