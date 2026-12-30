# SPDX-License-Identifier: Apache-2.0
"""Qwen3-ASR 0.6B Python SDK (PNPU)."""

from ._runtime import CpuOptions, PnpuOptions, Runtime, RuntimeNativeError
from .errors import (
    ASRError,
    BackendError,
    ClosedModelError,
    InputError,
    InvalidInputError,
    ModelLoadError,
    UnsupportedFeatureError,
)
from .model import (
    MAX_BATCH_SIZE,
    SUPPORTED_LANGUAGES,
    ASRModel,
    ASRStream,
    StreamUpdate,
    TranscriptionResult,
    TranscriptionStream,
)

__version__ = "2.0.0"

__all__ = [
    "MAX_BATCH_SIZE",
    "SUPPORTED_LANGUAGES",
    "ASRError",
    "ASRModel",
    "ASRStream",
    "BackendError",
    "ClosedModelError",
    "CpuOptions",
    "InputError",
    "InvalidInputError",
    "ModelLoadError",
    "PnpuOptions",
    "Runtime",
    "RuntimeNativeError",
    "StreamUpdate",
    "TranscriptionResult",
    "TranscriptionStream",
    "UnsupportedFeatureError",
    "__version__",
]
