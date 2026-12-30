# Python API

`pandora_qwen3_asr` · Speech recognition SDK for Qwen3-ASR-0.6B on Qualcomm NPU (PNPU).

## Quick start

```python
from pandora_qwen3_asr import ASRModel

with ASRModel.from_pretrained(
    "models/targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu",
    mmproj_file="models/targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu",
) as model:
    result = model.transcribe("examples/assets/zh_short.wav")
    print(result.language, result.text, result.duration_s, result.finish_reason)
```

## API overview

| Symbol | Purpose |
| --- | --- |
| `ASRModel.from_pretrained(model_file, *, mmproj_file, async_init=True, load_threads=3, runtime=None)` | Load encrypted `.pnpu` LM and audio encoder files onto the PNPU backend |
| `model.transcribe(audio, *, sample_rate=None, language=None, hotwords=None, channel=None, prompt=None, max_new_tokens=None)` | Synchronously transcribe one audio clip (up to 180 s) and return `TranscriptionResult` |
| `model.transcribe_batch(audios, *, sample_rate=None, language=None, hotwords=None, channel=None, prompt=None, max_new_tokens=None)` | Sequentially transcribe 1–8 audio clips (up to 180 s each) in one session and return `list[TranscriptionResult]` |
| `model.transcribe_stream(audio, *, sample_rate=None, language=None, hotwords=None, channel=None, prompt=None, max_new_tokens=None)` | Stream incremental decoded text updates (`TranscriptionStream`) for a single clip |
| `model.create_stream(*, sample_rate=16000, language=None, prompt=None, channel=None, chunk_size_sec=2.0, unfixed_chunk_num=2, unfixed_token_num=5)` | Open a native incremental streaming session (`ASRStream`) with 8 s window caching, prefix locking, and automatic rollover for unlimited-length audio |
| `model.backend` | Read-only backend identifier (`"pnpu"`) |
| `model.capabilities` | Read-only dictionary of backend capabilities and effective load configuration |
| `model.close()` | Release model resources (idempotent; also called automatically by `with`) |
| `TranscriptionResult` | Result dataclass with `text`, `duration_s`, `language`, `finish_reason`, and derived `is_complete` |
| `StreamUpdate` | Streaming update dataclass with `text`, `delta`, `committed_text`, `language`, `is_final` |
| `ASRStream` | Incremental streaming handle with `feed(pcm)`, `finish()`, `close()`, and context manager support |
| `Runtime`, `CpuOptions`, `PnpuOptions`, `RuntimeNativeError` | Advanced hardware configuration (see [Runtime](RUNTIME_API.md)) |
| `ASRError`, `InputError`, `InvalidInputError`, `UnsupportedFeatureError`, `ModelLoadError`, `BackendError`, `ClosedModelError` | SDK exception hierarchy (`InvalidInputError` is an alias of `InputError`) |

## Parameters

### Loading (`ASRModel.from_pretrained`)

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `model_file` | `str \| PathLike` | *(required)* | Path to the encrypted `.pnpu` LM weights file |
| `mmproj_file` | `str \| PathLike` | *(required)* | Path to the encrypted `.pnpu` audio encoder file |
| `async_init` | `bool` | `True` | Enable parallel initialization (`False` forces serial initialization) |
| `load_threads` | `int` | `3` | Parallel loader thread count (`>= 1`; ignored when `async_init=False`) |
| `runtime` | `Runtime \| None` | `None` | Optional `Runtime` configured with `CpuOptions` and/or `PnpuOptions` (passing unsupported backend options raises `UnsupportedFeatureError`) |

Unencrypted model files, missing paths, tampered headers, or downgraded `.pnpu` packages raise `InputError`. Passing a legacy `backend=` keyword argument raises `TypeError`.

### Transcription (`transcribe` / `transcribe_batch` / `transcribe_stream`)

| Parameter | Type | Default | Description |
| --- | --- | --- | --- |
| `audio` / `audios` | `str \| PathLike \| bytes \| np.ndarray` | *(required)* | File path, encoded audio bytes (WAV/FLAC/MP3), or floating-point PCM array of shape `(samples,)` or `(samples, channels)`. Integer PCM arrays are rejected with `InputError`. |
| `sample_rate` | `int \| None` | `None` | Required when `audio` is a PCM array (input sample rate in Hz; non-16 kHz audio is resampled using anti-aliased polyphase resampling). Must be `None` for file paths or encoded bytes. |
| `language` | `str \| None` | `None` | `None` or `"auto"` enables automatic language detection. Otherwise pass one of the 8 supported language names or ISO-639-1 / BCP-47 aliases listed below (case-insensitive; underscores normalized to hyphens). |
| `hotwords` | `Sequence[str] \| None` | `None` | Not supported by Qwen3-ASR; non-empty values raise `UnsupportedFeatureError` (use `prompt=` instead). |
| `channel` | `int \| None` | `None` | `None` uses mono directly or averages stereo `(L+R)/2`; multi-channel audio (`> 2` channels) requires an explicit 0-based channel index. |
| `prompt` | `str \| None` | `None` | Optional system context prompt for domain vocabulary or formatting guidance. |
| `max_new_tokens` | `int \| None` | `None` | Optional token cap (`>= 1`). `None` uses the SDK default safety cap. |

### Supported languages

Passing `language=None` or `language="auto"` enables **Auto** language detection; `result.language` always reports the canonical English language name (or `None` if unknown) and never `"auto"`.

| Canonical name | Accepted ISO-639-1 / BCP-47 aliases |
| --- | --- |
| `Chinese` | `zh`, `zh-cn`, `zh-hans`, `zh-sg`, `cmn` |
| `English` | `en`, `en-us`, `en-gb` |
| `Cantonese` | `yue`, `zh-hk`, `zh-yue` |
| `Japanese` | `ja`, `ja-jp` |
| `Korean` | `ko`, `ko-kr` |
| `French` | `fr`, `fr-fr` |
| `German` | `de`, `de-de` |
| `Spanish` | `es`, `es-es` |

Unsupported language strings or empty strings raise `InputError`.

### Batch transcription (`transcribe_batch`)

`transcribe_batch` accepts 1–8 complete clips (each up to 180 s) and processes them sequentially in a single session, returning results in input order. It is a convenience API that reuses weights and buffers and does not claim hardware batch speedup; if any clip is invalid, the entire call fails.

## Results and cleanup

### `TranscriptionResult`

| Field | Type | Meaning |
| --- | --- | --- |
| `text` | `str` | Complete decoded transcript |
| `duration_s` | `float` | Original input audio duration in seconds (`num_frames / sample_rate`) |
| `language` | `str \| None` | Canonical detected or forced language name, or `None` |
| `finish_reason` | `str` | `"stop"` (normal completion) or `"length"` (stopped at token limit) |
| `is_complete` | `bool` | Read-only property (`finish_reason == "stop"`) |

### Errors

| Exception | When |
| --- | --- |
| `InputError` (`InvalidInputError`) | Invalid audio/options, unsupported language, missing/unencrypted/tampered `.pnpu` model files, or audio exceeding the 180 s one-shot limit |
| `UnsupportedFeatureError` | Unsupported feature such as non-empty `hotwords` or an incompatible `Runtime` backend option |
| `ModelLoadError` | Native model or audio encoder initialization failure |
| `BackendError` | Native runtime or inference failure |
| `ClosedModelError` | Calling a method on a closed `ASRModel` or `ASRStream` |
| `ASRError` | Base class for all SDK exceptions |

### Lifecycle

Use `with ASRModel.from_pretrained(...) as model:` or call `model.close()` when finished. `close()` is idempotent and automatically closes any active streams before releasing native resources. Returned `TranscriptionResult` and `StreamUpdate` objects are pure Python dataclasses owned by the caller and remain valid after `close()`.

For `transcribe_stream()`, iterate until completion or close early via `with model.transcribe_stream(...) as stream:`; for `create_stream()`, call `stream.finish()` to flush remaining text and close the stream via `with` or `stream.close()`.

## Advanced

### Native incremental streaming (`create_stream`)

```python
import numpy as np
from pandora_qwen3_asr import ASRModel

with ASRModel.from_pretrained(
    "models/targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu",
    mmproj_file="models/targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu",
) as model:
    with model.create_stream(sample_rate=16000, language="zh") as stream:
        for chunk in audio_chunks:  # float32 numpy arrays
            update = stream.feed(chunk)
            if update.delta:
                print(update.delta, end="", flush=True)
        final = stream.finish()
        print("\nFinal:", final.text)
```

For CPU affinity, PNPU performance mode, and multi-NPU device selection, see [Runtime](RUNTIME_API.md).
