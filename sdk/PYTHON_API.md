# Python API

`pandora_qwen3_asr` · Loads Qwen3-ASR-0.6B model bundles and transcribes speech up to 20 seconds on Qualcomm NPU.

## Quick start

```python
from pandora_qwen3_asr import ASRModel

with ASRModel.from_pretrained("models") as model:
    result = model.transcribe("examples/assets/zh_short.wav")
    print(result.text, result.finish_reason)
```

## API overview

| Name | Signature | Returns | Purpose |
| --- | --- | --- | --- |
| `ASRModel.from_pretrained` | `(model_dir, *, runtime=None)` | `ASRModel` | Load a model folder |
| `ASRModel.transcribe` | `(audio, *, sample_rate=None, language=None, prompt=None, hotwords=None, channel=None, max_new_tokens=None)` | `TranscriptionResult` | Transcribe one audio clip (<= 20 s) |
| `ASRModel.transcribe_batch` | `(audios, *, sample_rate=None, language=None, prompt=None, hotwords=None, channel=None, max_new_tokens=None)` | `list[TranscriptionResult]` | Sequential convenience API: transcribe 1–8 audio clips (<= 20 s each) one by one in the same session and return results in input order (does not increase throughput) |
| `ASRModel.transcribe_stream` | `(audio, *, sample_rate=None, language=None, prompt=None, hotwords=None, channel=None, max_new_tokens=None)` | `TranscriptionStream` | Stream decoded text incrementally for one audio clip (<= 20 s) |
| `ASRModel.close` | `()` | `None` | Release the model; safe to call twice |
| `TranscriptionStream.close` | `()` | `None` | Cancel in-flight decoding and release stream resources |
| `TranscriptionStream.result` | property | `TranscriptionResult \| None` | Final result after normal stream completion |
| `MAX_BATCH_SIZE` | `int` | `8` | Maximum number of audio clips per `transcribe_batch()` call |
| `SUPPORTED_LANGUAGES` | `tuple[str, ...]` | 30 language names | Official language names accepted by `language=` |
| `__version__` | `str` | Package version | Public SDK version string |

## Parameters

### `ASRModel.from_pretrained`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `model_dir` | `str \| PathLike[str]` | required | Existing directory | Directory containing `models.json`, shared resources, and the device's SoC target |
| `runtime` | `Runtime \| None` | `None` | `Runtime` | Optional hardware settings; `None` applies the SDK defaults (see [Runtime](RUNTIME_API.md)) |

### `transcribe`, `transcribe_batch`, and `transcribe_stream`

| Parameter | Type | Default | Range / unit | Meaning |
| --- | --- | --- | --- | --- |
| `audio` / `audios` | `str \| PathLike[str] \| bytes \| bytearray \| numpy.ndarray` (or sequence of 1–8 items for `transcribe_batch`) | required | <= 20 s per clip | Audio file path, encoded audio bytes, or 1D/2D `float32` PCM array; clips longer than 20 s or invalid items fail the whole call with `InvalidInputError` |
| `sample_rate` | `int \| Sequence[int \| None] \| None` | `None` | Positive integer (Hz) | Required when an item is a `numpy.ndarray`; must be `None` for file paths or encoded bytes. `transcribe_batch` accepts either a single value or a per-item sequence |
| `language` | `str \| None` | `None` | `None` or one of `SUPPORTED_LANGUAGES` | `None` enables automatic language detection; passing an official language name (case-insensitive) forces that language. Dialect names, empty strings, and `"auto"` raise `InvalidInputError` |
| `prompt` | `str \| None` | `None` | UTF-8 text | Optional system context (such as proper nouns or domain terms) to guide recognition; guidance is best-effort and not guaranteed |
| `hotwords` | `Any` | `None` | `None` or empty | Not supported by Qwen3-ASR; passing any non-empty value raises `UnsupportedFeatureError` (use `prompt=` instead) |
| `channel` | `int \| None` | `None` | `>= 0` | Channel index for multi-channel audio; `None` downmixes channels to mono |
| `max_new_tokens` | `int \| None` | `None` | Positive integer | Maximum tokens to decode; `None` uses the model's default limit |

## Results and cleanup

### `TranscriptionResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `text` | `str` | Transcribed text (empty string for silent or non-speech input) |
| `language` | `str` | Detected or forced language name (empty string if none detected) |
| `duration_s` | `float` | Input audio duration in seconds |
| `finish_reason` | `str` | `"stop"` on normal completion, `"length"` if `max_new_tokens` was reached |
| `is_complete` | `bool` | `True` when `finish_reason == "stop"`, `False` if truncated or cancelled |

### `StreamUpdate`

| Field | Type | Meaning |
| --- | --- | --- |
| `delta` | `str` | Newly decoded text fragment |
| `text` | `str` | Accumulated decoded text so far |
| `language` | `str` | Detected or forced language name |

### Errors

| Exception | When |
| --- | --- |
| `ASRError` | Base class for all SDK errors |
| `InvalidInputError` | Invalid audio, missing or unexpected `sample_rate`, audio longer than 20 s, unsupported `language`, or invalid option types/ranges |
| `UnsupportedFeatureError` | Non-empty `hotwords` passed to `transcribe`, `transcribe_batch`, or `transcribe_stream` |
| `ModelLoadError` | Missing model files, invalid `models.json`, or target mismatch for the device SoC |
| `BackendError` | Native QNN or Genie execution error |
| `ClosedModelError` | Calling `transcribe`, `transcribe_batch`, or `transcribe_stream` after `close()` |

### Lifecycle

Use `ASRModel` as a context manager (`with ASRModel.from_pretrained(...) as model:`) or call `model.close()` when finished. Calling `close()` more than once is safe; calling `transcribe`, `transcribe_batch`, or `transcribe_stream` after `close()` raises `ClosedModelError`. Returned `TranscriptionResult` and `StreamUpdate` objects are immutable and independent of subsequent calls.

`transcribe_batch` is an approved Qwen3-ASR-0.6B contract extension providing a sequential convenience API: it validates all inputs up front (failing the whole call if any clip is invalid) and then runs each clip one by one in the same Genie session, reusing loaded weights and KV cache. It does not perform parallel batched execution or increase throughput over calling `transcribe` in a loop.

`transcribe_stream` runs decoded-text streaming: the full clip (<= 20 s) is encoded first, then decoded text deltas are yielded as tokens are generated (it is not live microphone streaming). Always use `with model.transcribe_stream(...) as stream:` or call `stream.close()` so early exit cancels decoding cleanly before the next request:

```python
with model.transcribe_stream("examples/assets/zh_short.wav") as stream:
    for update in stream:
        print(update.delta, end="", flush=True)
    result = stream.result
```

## Advanced

For audio longer than 20 seconds, split the waveform in application code near natural low-energy boundaries before calling `transcribe`; see the [examples](../examples/README.md). For CPU affinity, QNN performance modes, priority, and NPU device selection, see [Runtime](RUNTIME_API.md).
