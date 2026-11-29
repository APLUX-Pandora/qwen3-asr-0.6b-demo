# SPDX-License-Identifier: Apache-2.0
"""Exception hierarchy for pandora_qwen3_asr."""


class ASRError(Exception):
    """Base error raised by the Qwen3-ASR SDK."""


class InvalidInputError(ASRError, ValueError):
    """Raised when input audio, language, prompt, or options are invalid."""


class UnsupportedFeatureError(ASRError):
    """Raised when a caller requests a feature not supported by Qwen3-ASR (e.g. hotwords)."""


class ModelLoadError(ASRError):
    """Raised when a model directory cannot be loaded or does not match the device SoC."""


class BackendError(ASRError):
    """Raised when the QNN or Genie backend fails during inference."""


class ClosedModelError(ASRError):
    """Raised when calling an operation on a closed ASRModel."""


__all__ = [
    "ASRError",
    "BackendError",
    "ClosedModelError",
    "InvalidInputError",
    "ModelLoadError",
    "UnsupportedFeatureError",
]
