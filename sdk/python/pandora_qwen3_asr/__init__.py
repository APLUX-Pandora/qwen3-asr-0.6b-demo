# SPDX-License-Identifier: Apache-2.0
"""Qwen3-ASR 0.6B Python SDK."""

from ._runtime import CpuOptions, QnnOptions, Runtime, RuntimeNativeError
from .errors import (
    ASRError,
    BackendError,
    ClosedModelError,
    InvalidInputError,
    ModelLoadError,
    UnsupportedFeatureError,
)
from .model import (
    MAX_BATCH_SIZE,
    SUPPORTED_LANGUAGES,
    ASRModel,
    StreamUpdate,
    TranscriptionResult,
    TranscriptionStream,
)

__version__ = "1.0.0"

__all__ = [
    "MAX_BATCH_SIZE",
    "SUPPORTED_LANGUAGES",
    "ASRError",
    "ASRModel",
    "BackendError",
    "ClosedModelError",
    "CpuOptions",
    "InvalidInputError",
    "ModelLoadError",
    "QnnOptions",
    "Runtime",
    "RuntimeNativeError",
    "StreamUpdate",
    "TranscriptionResult",
    "TranscriptionStream",
    "UnsupportedFeatureError",
    "__version__",
]
