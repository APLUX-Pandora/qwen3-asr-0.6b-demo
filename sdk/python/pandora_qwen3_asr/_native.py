# SPDX-License-Identifier: Apache-2.0
"""ctypes bindings for libpandora_qwen3_asr.so."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path

import pandora_runtime

from .errors import (
    ASRError,
    BackendError,
    InvalidInputError,
    ModelLoadError,
    UnsupportedFeatureError,
)

PQ3ASR_OK = 0
PQ3ASR_ERR_INVALID_ARG = 1
PQ3ASR_ERR_UNSUPPORTED = 2
PQ3ASR_ERR_AUDIO_TOO_LONG = 3
PQ3ASR_ERR_MODEL_LOAD = 4
PQ3ASR_ERR_BACKEND = 5
PQ3ASR_ERR_CANCELLED = 6
PQ3ASR_ERR_INTERNAL = 7
PQ3ASR_MAX_BATCH_SIZE = 8


class PQ3ASRErrorStruct(ctypes.Structure):
    _fields_ = [
        ("code", ctypes.c_int),
        ("message", ctypes.c_void_p),
    ]


class PQ3ASRAudioInputStruct(ctypes.Structure):
    _fields_ = [
        ("pcm", ctypes.POINTER(ctypes.c_float)),
        ("num_frames", ctypes.c_size_t),
        ("sample_rate", ctypes.c_uint32),
        ("num_channels", ctypes.c_uint32),
    ]


class PQ3ASRLoadOptionsStruct(ctypes.Structure):
    _fields_ = [
        ("model_file", ctypes.c_char_p),
        ("mmproj_file", ctypes.c_char_p),
        ("async_init", ctypes.c_int32),
        ("load_threads", ctypes.c_uint32),
    ]


class PQ3ASROptionsStruct(ctypes.Structure):
    _fields_ = [
        ("language", ctypes.c_char_p),
        ("prompt", ctypes.c_char_p),
        ("channel", ctypes.c_int32),
        ("max_new_tokens", ctypes.c_uint32),
    ]


class PQ3ASRResultStruct(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_void_p),
        ("language", ctypes.c_void_p),
        ("duration_s", ctypes.c_double),
        ("finish_reason", ctypes.c_void_p),
    ]


class PQ3ASRStreamOptionsStruct(ctypes.Structure):
    _fields_ = [
        ("sample_rate", ctypes.c_uint32),
        ("language", ctypes.c_char_p),
        ("prompt", ctypes.c_char_p),
        ("channel", ctypes.c_int32),
        ("chunk_size_sec", ctypes.c_float),
        ("unfixed_chunk_num", ctypes.c_uint32),
        ("unfixed_token_num", ctypes.c_uint32),
    ]


class PQ3ASRStreamUpdateStruct(ctypes.Structure):
    _fields_ = [
        ("text", ctypes.c_void_p),
        ("delta", ctypes.c_void_p),
        ("committed_text", ctypes.c_void_p),
        ("language", ctypes.c_void_p),
        ("is_final", ctypes.c_int32),
    ]


STREAM_CB_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_void_p,
)

_LIB: ctypes.CDLL | None = None
_RUNTIME_LIB: ctypes.CDLL | None = None


def _find_library() -> Path:
    env_path = os.environ.get("PANDORA_QWEN3_ASR_LIB")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "lib" / "libpandora_qwen3_asr.so",
        pkg_dir.parent.parent / "lib" / "libpandora_qwen3_asr.so",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise ModelLoadError(
        "libpandora_qwen3_asr.so not found in SDK installation; "
        f"checked {', '.join(str(c) for c in candidates)}"
    )


def _preload_runtime_library() -> None:
    global _RUNTIME_LIB
    if _RUNTIME_LIB is not None:
        return
    rt_dir = Path(pandora_runtime.__file__).resolve().parent
    rt_so = rt_dir / "libpandora_runtime.so.5"
    if rt_so.is_file():
        _RUNTIME_LIB = ctypes.CDLL(str(rt_so), mode=ctypes.RTLD_GLOBAL)


def load_library() -> ctypes.CDLL:
    global _LIB
    if _LIB is not None:
        return _LIB

    _preload_runtime_library()
    lib_path = _find_library()
    lib = ctypes.CDLL(str(lib_path))

    lib.pq3asr_version.argtypes = []
    lib.pq3asr_version.restype = ctypes.c_char_p

    lib.pq3asr_default_options.argtypes = []
    lib.pq3asr_default_options.restype = PQ3ASROptionsStruct

    lib.pq3asr_default_load_options.argtypes = []
    lib.pq3asr_default_load_options.restype = PQ3ASRLoadOptionsStruct

    lib.pq3asr_default_stream_options.argtypes = []
    lib.pq3asr_default_stream_options.restype = PQ3ASRStreamOptionsStruct

    lib.pq3asr_create_ex.argtypes = [
        ctypes.POINTER(PQ3ASRLoadOptionsStruct),
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(PQ3ASRErrorStruct),
    ]
    lib.pq3asr_create_ex.restype = ctypes.c_int

    lib.pq3asr_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(PQ3ASRErrorStruct),
    ]
    lib.pq3asr_create.restype = ctypes.c_int

    lib.pq3asr_destroy.argtypes = [ctypes.c_void_p]
    lib.pq3asr_destroy.restype = None

    lib.pq3asr_transcribe.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(PQ3ASROptionsStruct),
        ctypes.POINTER(PQ3ASRResultStruct),
        ctypes.POINTER(PQ3ASRErrorStruct),
    ]
    lib.pq3asr_transcribe.restype = ctypes.c_int

    lib.pq3asr_transcribe_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(PQ3ASRAudioInputStruct),
        ctypes.c_size_t,
        ctypes.POINTER(PQ3ASROptionsStruct),
        ctypes.POINTER(PQ3ASRResultStruct),
        ctypes.POINTER(PQ3ASRErrorStruct),
    ]
    lib.pq3asr_transcribe_batch.restype = ctypes.c_int

    lib.pq3asr_transcribe_stream.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(PQ3ASROptionsStruct),
        STREAM_CB_TYPE,
        ctypes.c_void_p,
        ctypes.POINTER(PQ3ASRResultStruct),
        ctypes.POINTER(PQ3ASRErrorStruct),
    ]
    lib.pq3asr_transcribe_stream.restype = ctypes.c_int


    lib.pq3asr_model_decode_audio_file.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(PQ3ASRErrorStruct),
    ]
    lib.pq3asr_model_decode_audio_file.restype = ctypes.c_int

    lib.pq3asr_model_decode_audio_bytes.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(PQ3ASRErrorStruct),
    ]
    lib.pq3asr_model_decode_audio_bytes.restype = ctypes.c_int

    lib.pq3asr_audio_free.argtypes = [ctypes.POINTER(ctypes.c_float)]
    lib.pq3asr_audio_free.restype = None

    lib.pq3asr_stream_create.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(PQ3ASRStreamOptionsStruct),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(PQ3ASRErrorStruct),
    ]
    lib.pq3asr_stream_create.restype = ctypes.c_int

    lib.pq3asr_stream_feed.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_size_t,
        ctypes.c_uint32,
        ctypes.POINTER(PQ3ASRStreamUpdateStruct),
        ctypes.POINTER(PQ3ASRErrorStruct),
    ]
    lib.pq3asr_stream_feed.restype = ctypes.c_int

    lib.pq3asr_stream_finish.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(PQ3ASRResultStruct),
        ctypes.POINTER(PQ3ASRErrorStruct),
    ]
    lib.pq3asr_stream_finish.restype = ctypes.c_int

    lib.pq3asr_stream_destroy.argtypes = [ctypes.c_void_p]
    lib.pq3asr_stream_destroy.restype = None

    lib.pq3asr_stream_update_free.argtypes = [ctypes.POINTER(PQ3ASRStreamUpdateStruct)]
    lib.pq3asr_stream_update_free.restype = None

    lib.pq3asr_result_free.argtypes = [ctypes.POINTER(PQ3ASRResultStruct)]
    lib.pq3asr_result_free.restype = None

    lib.pq3asr_error_free.argtypes = [ctypes.POINTER(PQ3ASRErrorStruct)]
    lib.pq3asr_error_free.restype = None

    _LIB = lib
    return lib


def decode_c_str(ptr: int | None, *, errors: str = "strict") -> str:
    if not ptr:
        return ""
    raw = ctypes.c_char_p(ptr).value
    if not raw:
        return ""
    if errors == "strict":
        try:
            return raw.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise BackendError(f"native returned invalid UTF-8 bytes: {exc}") from exc
    return raw.decode("utf-8", errors=errors)


def raise_for_status(lib: ctypes.CDLL, status: int, err: PQ3ASRErrorStruct) -> None:
    try:
        msg = decode_c_str(err.message, errors="replace") or f"native error code {status}"
    finally:
        lib.pq3asr_error_free(ctypes.byref(err))

    if status in (PQ3ASR_ERR_INVALID_ARG, PQ3ASR_ERR_AUDIO_TOO_LONG):
        raise InvalidInputError(msg)
    if status == PQ3ASR_ERR_UNSUPPORTED:
        raise UnsupportedFeatureError(msg)
    if status == PQ3ASR_ERR_MODEL_LOAD:
        raise ModelLoadError(msg)
    if status == PQ3ASR_ERR_BACKEND:
        raise BackendError(msg)
    raise ASRError(msg)
