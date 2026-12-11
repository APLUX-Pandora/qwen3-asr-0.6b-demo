# SPDX-License-Identifier: Apache-2.0
"""Public ASRModel, TranscriptionResult, and TranscriptionStream classes."""

from __future__ import annotations

import ctypes
import io
import os
import queue
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing_extensions import Self  # noqa: UP035

import numpy as np
import soundfile as sf

from ._native import (
    PQ3ASR_ERR_CANCELLED,
    PQ3ASR_MAX_BATCH_SIZE,
    PQ3ASR_OK,
    STREAM_CB_TYPE,
    PQ3ASRAudioInputStruct,
    PQ3ASRErrorStruct,
    PQ3ASRResultStruct,
    decode_c_str,
    load_library,
    raise_for_status,
)
from ._runtime import Runtime
from .errors import (
    ASRError,
    BackendError,
    ClosedModelError,
    InvalidInputError,
    UnsupportedFeatureError,
)

MAX_BATCH_SIZE: int = PQ3ASR_MAX_BATCH_SIZE

SUPPORTED_LANGUAGES: tuple[str, ...] = (
    "Chinese",
    "English",
    "Cantonese",
    "Japanese",
    "Korean",
    "French",
    "German",
    "Spanish",
)

_SUPPORTED_LANG_MAP: dict[str, str] = {lang.lower(): lang for lang in SUPPORTED_LANGUAGES}
_MAX_INT32 = 0x7FFFFFFF
_MAX_UINT32 = 0xFFFFFFFF


@dataclass(frozen=True)
class TranscriptionResult:
    """Completed transcription output."""

    text: str
    language: str
    duration_s: float
    finish_reason: str = "stop"

    @property
    def is_complete(self) -> bool:
        return self.finish_reason == "stop"


@dataclass(frozen=True)
class StreamUpdate:
    """Incremental text update emitted during decoding by transcribe_stream()."""

    delta: str
    text: str
    language: str


def _normalize_language(language: str | None) -> str | None:
    if language is None:
        return None
    if not isinstance(language, str):
        raise InvalidInputError(f"language must be str or None, got {type(language).__name__}")
    stripped = language.strip()
    if not stripped:
        raise InvalidInputError("language must not be empty; pass None or 'auto' for automatic detection")
    lower = stripped.lower()
    if lower == "auto":
        return None
    canonical = _SUPPORTED_LANG_MAP.get(lower)
    if canonical is None:
        supported = ", ".join(SUPPORTED_LANGUAGES)
        raise InvalidInputError(
            f"Unsupported language {language!r}. Pass None, 'auto', or one of: {supported}."
        )
    return canonical


def _validate_options(
    *,
    language: str | None,
    prompt: str | None,
    hotwords: Any,
    channel: int | None,
    max_new_tokens: int | None,
) -> tuple[str | None, bytes | None, int, int]:
    if hotwords is not None:
        if isinstance(hotwords, (str, bytes)):
            has_hotwords = len(hotwords.strip()) > 0
        elif isinstance(hotwords, (list, tuple, set, dict)):
            has_hotwords = len(hotwords) > 0
        else:
            has_hotwords = True
        if has_hotwords:
            raise UnsupportedFeatureError(
                "Qwen3-ASR does not support a dedicated hotwords mechanism; "
                "pass domain terms or names via prompt= as system context instead."
            )

    norm_lang = _normalize_language(language)

    prompt_bytes: bytes | None = None
    if prompt is not None:
        if not isinstance(prompt, str):
            raise InvalidInputError(f"prompt must be str or None, got {type(prompt).__name__}")
        if "\x00" in prompt:
            raise InvalidInputError("prompt must not contain NUL characters")
        try:
            prompt_bytes = prompt.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise InvalidInputError(f"prompt cannot be encoded as UTF-8: {exc}") from exc

    if channel is None:
        c_channel = -1
    elif isinstance(channel, bool) or not isinstance(channel, int) or channel < 0 or channel > _MAX_INT32:
        raise InvalidInputError(
            f"channel must be an int in [0, {_MAX_INT32}] or None, got {channel!r}"
        )
    else:
        c_channel = channel

    if max_new_tokens is None:
        c_max_tokens = 0
    elif (
        isinstance(max_new_tokens, bool)
        or not isinstance(max_new_tokens, int)
        or max_new_tokens <= 0
        or max_new_tokens > _MAX_UINT32
    ):
        raise InvalidInputError(
            f"max_new_tokens must be an int in [1, {_MAX_UINT32}] or None, got {max_new_tokens!r}"
        )
    else:
        c_max_tokens = max_new_tokens

    return norm_lang, prompt_bytes, c_channel, c_max_tokens


def _load_audio_array(
    audio: str | os.PathLike[str] | bytes | bytearray | np.ndarray,
    sample_rate: int | None,
) -> tuple[np.ndarray, int, int]:
    if isinstance(audio, (str, os.PathLike)):
        if sample_rate is not None:
            raise InvalidInputError("sample_rate must not be set when audio is a file path")
        path = Path(audio)
        if not path.is_file():
            raise InvalidInputError(f"audio file not found: {path}")
        try:
            data, sr = sf.read(str(path), dtype="float32", always_2d=False)
        except Exception as exc:
            raise InvalidInputError(f"failed to read audio file {path}: {exc}") from exc
    elif isinstance(audio, (bytes, bytearray)):
        if sample_rate is not None:
            raise InvalidInputError("sample_rate must not be set when audio is encoded bytes")
        try:
            data, sr = sf.read(io.BytesIO(audio), dtype="float32", always_2d=False)
        except Exception as exc:
            raise InvalidInputError(f"failed to decode audio bytes: {exc}") from exc
    elif isinstance(audio, np.ndarray):
        if sample_rate is None or isinstance(sample_rate, bool) or not isinstance(sample_rate, int) or sample_rate <= 0:
            raise InvalidInputError(
                "sample_rate must be a positive int when audio is a numpy.ndarray"
            )
        if not np.issubdtype(audio.dtype, np.floating):
            raise InvalidInputError(
                f"audio ndarray must have a floating-point dtype, got {audio.dtype}"
            )
        data = audio
        sr = sample_rate
    else:
        raise InvalidInputError(
            f"audio must be a file path, encoded bytes, or numpy.ndarray, got {type(audio).__name__}"
        )

    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 1:
        num_channels = 1
    elif arr.ndim == 2:
        num_channels = int(arr.shape[1])
    else:
        raise InvalidInputError(f"audio array must be 1D or 2D, got shape {arr.shape}")

    if arr.shape[0] == 0:
        raise InvalidInputError("audio is empty")

    arr = np.ascontiguousarray(arr, dtype=np.float32)
    return arr, int(sr), num_channels


class TranscriptionStream:
    """Context-managed iterator yielding incremental text updates as the decoder generates tokens."""

    def __init__(
        self,
        model: ASRModel,
        arr: np.ndarray,
        sample_rate: int,
        num_channels: int,
        language: str | None,
        prompt_bytes: bytes | None,
        channel: int,
        max_new_tokens: int,
    ) -> None:
        self._model = model
        self._arr = arr
        self._sample_rate = sample_rate
        self._num_channels = num_channels
        self._language = language
        self._prompt_bytes = prompt_bytes
        self._channel = channel
        self._max_new_tokens = max_new_tokens

        self._queue: queue.Queue[StreamUpdate | BaseException | None] = queue.Queue()
        self._cancel = threading.Event()
        self._done = threading.Event()
        self._closed = False
        self._result: TranscriptionResult | None = None
        self._error: BaseException | None = None
        self._accum_text: list[str] = []

        self._thread = threading.Thread(target=self._run, name="pq3asr-stream", daemon=True)
        self._model._register_and_start_stream(self, self._thread)

    @property
    def result(self) -> TranscriptionResult | None:
        return self._result

    def _run(self) -> None:
        lib = self._model._lib
        c_res = PQ3ASRResultStruct()
        c_err = PQ3ASRErrorStruct()
        have_res = False
        try:
            with self._model._lock:
                if self._model._handle is None:
                    self._error = ClosedModelError("ASRModel is closed")
                    self._queue.put(self._error)
                    return

                opts = lib.pq3asr_default_options()
                lang_bytes = self._language.encode("utf-8") if self._language is not None else None
                opts.language = lang_bytes
                opts.prompt = self._prompt_bytes
                opts.channel = self._channel
                opts.max_new_tokens = self._max_new_tokens

                def _on_delta(delta_p: bytes | None, lang_p: bytes | None, _user: Any) -> int:
                    if self._cancel.is_set():
                        return 1
                    try:
                        delta = delta_p.decode("utf-8") if delta_p else ""
                        lang = lang_p.decode("utf-8") if lang_p else ""
                    except UnicodeDecodeError as exc:
                        self._error = BackendError(f"native SDK streamed invalid UTF-8 bytes: {exc}")
                        self._queue.put(self._error)
                        self._cancel.set()
                        return 1
                    if delta:
                        self._accum_text.append(delta)
                        self._queue.put(StreamUpdate(delta=delta, text="".join(self._accum_text), language=lang))
                    return 1 if self._cancel.is_set() else 0

                cb = STREAM_CB_TYPE(_on_delta)
                pcm_ptr = self._arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                status = lib.pq3asr_transcribe_stream(
                    self._model._handle,
                    pcm_ptr,
                    ctypes.c_size_t(self._arr.shape[0]),
                    ctypes.c_uint32(self._sample_rate),
                    ctypes.c_uint32(self._num_channels),
                    ctypes.byref(opts),
                    cb,
                    None,
                    ctypes.byref(c_res),
                    ctypes.byref(c_err),
                )
                have_res = True

                if status == PQ3ASR_OK:
                    finish_reason = decode_c_str(c_res.finish_reason) or "stop"
                    self._result = TranscriptionResult(
                        text=decode_c_str(c_res.text),
                        language=decode_c_str(c_res.language),
                        duration_s=float(c_res.duration_s),
                        finish_reason=finish_reason,
                    )
                    lib.pq3asr_error_free(ctypes.byref(c_err))
                elif status == PQ3ASR_ERR_CANCELLED:
                    lib.pq3asr_error_free(ctypes.byref(c_err))
                else:
                    try:
                        raise_for_status(lib, status, c_err)
                    except ASRError as exc:
                        self._error = exc
                        self._queue.put(exc)
        except BaseException as exc:  # noqa: BLE001
            self._error = exc
            self._queue.put(exc)
        finally:
            if have_res:
                lib.pq3asr_result_free(ctypes.byref(c_res))
            self._model._unregister_stream(self)
            self._queue.put(None)
            self._done.set()

    def __iter__(self) -> Iterator[StreamUpdate]:
        return self

    def __next__(self) -> StreamUpdate:
        if self._closed:
            raise StopIteration
        item = self._queue.get()
        if item is None:
            self._thread.join()
            raise StopIteration
        if isinstance(item, BaseException):
            self._thread.join()
            raise item
        return item

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._cancel.set()
        self._thread.join()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()


class ASRModel:
    """Qwen3-ASR 0.6B speech recognition model."""

    def __init__(self, lib: ctypes.CDLL, handle: ctypes.c_void_p, runtime: Runtime, owns_runtime: bool) -> None:
        self._lib = lib
        self._handle: ctypes.c_void_p | None = handle
        self._runtime: Runtime | None = runtime
        self._owns_runtime = owns_runtime
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._closing = False
        self._active_streams: set[TranscriptionStream] = set()

    def _register_and_start_stream(self, stream: TranscriptionStream, thread: threading.Thread) -> None:
        with self._state_lock:
            if self._closing or self._handle is None:
                raise ClosedModelError("ASRModel is closed")
            self._active_streams.add(stream)
            try:
                thread.start()
            except BaseException:
                self._active_streams.discard(stream)
                raise

    def _unregister_stream(self, stream: TranscriptionStream) -> None:
        with self._state_lock:
            self._active_streams.discard(stream)

    @classmethod
    def from_pretrained(cls, model_dir: str | os.PathLike[str], *, runtime: Runtime | None = None) -> ASRModel:
        if not isinstance(model_dir, (str, os.PathLike)):
            raise InvalidInputError(f"model_dir must be a path, got {type(model_dir).__name__}")
        if runtime is not None and not isinstance(runtime, Runtime):
            raise InvalidInputError(f"runtime must be a Runtime or None, got {type(runtime).__name__}")

        lib = load_library()
        if runtime is None:
            owns_runtime = True
            rt = Runtime()
        else:
            owns_runtime = False
            rt = runtime

        handle = ctypes.c_void_p()
        c_err = PQ3ASRErrorStruct()
        try:
            with rt.borrow_handle() as rt_handle:
                status = lib.pq3asr_create(
                    os.fspath(model_dir).encode("utf-8"),
                    rt_handle,
                    ctypes.byref(handle),
                    ctypes.byref(c_err),
                )
            if status != PQ3ASR_OK:
                raise_for_status(lib, status, c_err)
            lib.pq3asr_error_free(ctypes.byref(c_err))
        except Exception:
            if owns_runtime:
                rt.close()
            raise

        return cls(lib=lib, handle=handle, runtime=rt, owns_runtime=owns_runtime)

    def _require_open(self) -> ctypes.c_void_p:
        if self._closing or self._handle is None:
            raise ClosedModelError("ASRModel is closed")
        return self._handle

    def transcribe(
        self,
        audio: str | os.PathLike[str] | bytes | bytearray | np.ndarray,
        *,
        sample_rate: int | None = None,
        language: str | None = None,
        prompt: str | None = None,
        hotwords: Any = None,
        channel: int | None = None,
        max_new_tokens: int | None = None,
    ) -> TranscriptionResult:
        norm_lang, prompt_bytes, c_channel, c_max_tokens = _validate_options(
            language=language,
            prompt=prompt,
            hotwords=hotwords,
            channel=channel,
            max_new_tokens=max_new_tokens,
        )
        arr, sr, num_channels = _load_audio_array(audio, sample_rate)

        with self._lock:
            handle = self._require_open()
            opts = self._lib.pq3asr_default_options()
            lang_bytes = norm_lang.encode("utf-8") if norm_lang is not None else None
            opts.language = lang_bytes
            opts.prompt = prompt_bytes
            opts.channel = c_channel
            opts.max_new_tokens = c_max_tokens

            c_res = PQ3ASRResultStruct()
            c_err = PQ3ASRErrorStruct()
            pcm_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            status = self._lib.pq3asr_transcribe(
                handle,
                pcm_ptr,
                ctypes.c_size_t(arr.shape[0]),
                ctypes.c_uint32(sr),
                ctypes.c_uint32(num_channels),
                ctypes.byref(opts),
                ctypes.byref(c_res),
                ctypes.byref(c_err),
            )
            try:
                if status != PQ3ASR_OK:
                    raise_for_status(self._lib, status, c_err)
                self._lib.pq3asr_error_free(ctypes.byref(c_err))
                finish_reason = decode_c_str(c_res.finish_reason) or "stop"
                return TranscriptionResult(
                    text=decode_c_str(c_res.text),
                    language=decode_c_str(c_res.language),
                    duration_s=float(c_res.duration_s),
                    finish_reason=finish_reason,
                )
            finally:
                self._lib.pq3asr_result_free(ctypes.byref(c_res))

    MAX_BATCH_SIZE: int = MAX_BATCH_SIZE

    def transcribe_batch(
        self,
        audios: Sequence[str | os.PathLike[str] | bytes | bytearray | np.ndarray],
        *,
        sample_rate: int | Sequence[int | None] | None = None,
        language: str | None = None,
        prompt: str | None = None,
        hotwords: Any = None,
        channel: int | None = None,
        max_new_tokens: int | None = None,
    ) -> list[TranscriptionResult]:
        if isinstance(audios, (str, bytes, bytearray, os.PathLike, np.ndarray)) or not isinstance(
            audios, Sequence
        ):
            raise InvalidInputError(
                "audios must be a sequence of audio paths, encoded bytes, or float32 PCM arrays"
            )
        audio_items = list(audios)
        batch_size = len(audio_items)
        if batch_size == 0 or batch_size > MAX_BATCH_SIZE:
            raise InvalidInputError(
                f"audios must contain between 1 and {MAX_BATCH_SIZE} items, got {batch_size}"
            )

        if sample_rate is None or (isinstance(sample_rate, int) and not isinstance(sample_rate, bool)):
            sample_rates: list[int | None] = [sample_rate] * batch_size
        elif isinstance(sample_rate, Sequence) and not isinstance(sample_rate, (str, bytes, bytearray)):
            if len(sample_rate) != batch_size:
                raise InvalidInputError(
                    f"sample_rate sequence length ({len(sample_rate)}) must match audios length ({batch_size})"
                )
            sample_rates = list(sample_rate)
        else:
            raise InvalidInputError(
                f"sample_rate must be an int, a sequence of int/None, or None, got {type(sample_rate).__name__}"
            )

        norm_lang, prompt_bytes, c_channel, c_max_tokens = _validate_options(
            language=language,
            prompt=prompt,
            hotwords=hotwords,
            channel=channel,
            max_new_tokens=max_new_tokens,
        )

        prepared = [
            _load_audio_array(item, sr_i)
            for item, sr_i in zip(audio_items, sample_rates)
        ]

        with self._lock:
            handle = self._require_open()
            opts = self._lib.pq3asr_default_options()
            lang_bytes = norm_lang.encode("utf-8") if norm_lang is not None else None
            opts.language = lang_bytes
            opts.prompt = prompt_bytes
            opts.channel = c_channel
            opts.max_new_tokens = c_max_tokens

            c_inputs = (PQ3ASRAudioInputStruct * batch_size)()
            for i, (arr, sr, num_channels) in enumerate(prepared):
                c_inputs[i].pcm = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                c_inputs[i].num_frames = ctypes.c_size_t(arr.shape[0])
                c_inputs[i].sample_rate = ctypes.c_uint32(sr)
                c_inputs[i].num_channels = ctypes.c_uint32(num_channels)

            c_results = (PQ3ASRResultStruct * batch_size)()
            c_err = PQ3ASRErrorStruct()
            status = self._lib.pq3asr_transcribe_batch(
                handle,
                c_inputs,
                ctypes.c_size_t(batch_size),
                ctypes.byref(opts),
                c_results,
                ctypes.byref(c_err),
            )
            try:
                if status != PQ3ASR_OK:
                    raise_for_status(self._lib, status, c_err)
                self._lib.pq3asr_error_free(ctypes.byref(c_err))
                results: list[TranscriptionResult] = []
                for i in range(batch_size):
                    finish_reason = decode_c_str(c_results[i].finish_reason) or "stop"
                    results.append(
                        TranscriptionResult(
                            text=decode_c_str(c_results[i].text),
                            language=decode_c_str(c_results[i].language),
                            duration_s=float(c_results[i].duration_s),
                            finish_reason=finish_reason,
                        )
                    )
                return results
            finally:
                for i in range(batch_size):
                    self._lib.pq3asr_result_free(ctypes.byref(c_results[i]))

    def transcribe_stream(
        self,
        audio: str | os.PathLike[str] | bytes | bytearray | np.ndarray,
        *,
        sample_rate: int | None = None,
        language: str | None = None,
        prompt: str | None = None,
        hotwords: Any = None,
        channel: int | None = None,
        max_new_tokens: int | None = None,
    ) -> TranscriptionStream:
        self._require_open()
        norm_lang, prompt_bytes, c_channel, c_max_tokens = _validate_options(
            language=language,
            prompt=prompt,
            hotwords=hotwords,
            channel=channel,
            max_new_tokens=max_new_tokens,
        )
        arr, sr, num_channels = _load_audio_array(audio, sample_rate)
        return TranscriptionStream(
            model=self,
            arr=arr,
            sample_rate=sr,
            num_channels=num_channels,
            language=norm_lang,
            prompt_bytes=prompt_bytes,
            channel=c_channel,
            max_new_tokens=c_max_tokens,
        )

    def close(self) -> None:
        with self._state_lock:
            self._closing = True
            active_streams = list(self._active_streams)

        for stream in active_streams:
            stream.close()

        with self._lock:
            handle = self._handle
            self._handle = None
            rt = self._runtime
            owns = self._owns_runtime
            self._runtime = None
            self._owns_runtime = False

        if handle is not None:
            self._lib.pq3asr_destroy(handle)
        if owns and rt is not None:
            rt.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()

    def __del__(self) -> None:
        if getattr(self, '_handle', None) is not None:
            self.close()
