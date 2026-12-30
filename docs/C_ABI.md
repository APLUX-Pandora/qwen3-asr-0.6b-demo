# C ABI

`sdk/include/pandora_qwen3_asr.h` · `sdk/lib/libpandora_qwen3_asr.so` · Loads encrypted Qwen3-ASR-0.6B `.pnpu` model pairs and transcribes speech on Qualcomm NPU (up to 180 s offline or unlimited native streaming).

## Build and link

First install the Runtime wheel and SDK in your active environment (see [SDK installation](../sdk/README.md#install)).

From the Demo root, compile against the shipped header and single-library PNPU binary (`sdk/lib/libpandora_qwen3_asr.so`, with 5-architecture DSP libraries under `sdk/lib/pnpu/`):

```bash
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -I sdk/include your_app.c \
  -L sdk/lib -L"$runtime_dir" \
  -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed \
  -Wl,-rpath,"$runtime_dir" \
  -l pandora_qwen3_asr -Wl,-rpath,'$ORIGIN/sdk/lib' \
  -o your_app
```

`libpandora_qwen3_asr.so` automatically locates its companion DSP libraries in `sdk/lib/pnpu/` relative to its own directory.

## Lifecycle

1. Initialize load options with `pq3asr_default_load_options()` and set `model_file` and `mmproj_file` to the encrypted `.pnpu` package paths (or call `pq3asr_create()`).
2. Create a model handle via `pq3asr_create_ex(&load_opts, runtime, &model, &err)` (pass `runtime = NULL` to use the SDK default Runtime).
3. Run offline transcription (`pq3asr_transcribe`, `pq3asr_transcribe_batch`, `pq3asr_transcribe_stream`, `pq3asr_transcribe_file`) or incremental streaming (`pq3asr_stream_create` → `pq3asr_stream_feed` → `pq3asr_stream_finish` → `pq3asr_stream_destroy`).
4. Free returned results, stream updates, and errors with `pq3asr_result_free`, `pq3asr_stream_update_free`, and `pq3asr_error_free`.
5. Destroy the model with `pq3asr_destroy(model)`.

## Functions

| Function | Purpose | Return |
| --- | --- | --- |
| `pq3asr_version()` | Return SDK version string (`"2.0.0"`) | `const char*` |
| `pq3asr_default_options()` | Return default `pq3asr_options_t` | `pq3asr_options_t` |
| `pq3asr_default_load_options()` | Return default `pq3asr_load_options_t` (`async_init=1`, `load_threads=3`) | `pq3asr_load_options_t` |
| `pq3asr_default_stream_options()` | Return default `pq3asr_stream_options_t` | `pq3asr_stream_options_t` |
| `pq3asr_create(model_file, mmproj_file, runtime, out_model, out_err)` | Convenience wrapper around `pq3asr_create_ex` with default load options | `pq3asr_status_t` |
| `pq3asr_create_ex(load_opts, runtime, out_model, out_err)` | Load encrypted `.pnpu` LM and audio encoder files with optional `Runtime` | `pq3asr_status_t` |
| `pq3asr_destroy(model)` | Destroy a model handle (`NULL` is a no-op) | `void` |
| `pq3asr_transcribe(model, pcm, num_frames, sample_rate, num_channels, opts, out_result, out_err)` | Synchronously transcribe float32 PCM (up to 180 s) | `pq3asr_status_t` |
| `pq3asr_transcribe_batch(model, inputs, num_inputs, opts, out_results, out_err)` | Sequentially transcribe 1–8 audio clips in one session | `pq3asr_status_t` |
| `pq3asr_transcribe_stream(model, pcm, num_frames, sample_rate, num_channels, opts, cb, user_data, out_result, out_err)` | Transcribe float32 PCM and invoke `cb` for incremental text deltas | `pq3asr_status_t` |
| `pq3asr_transcribe_file(model, audio_path, opts, out_result, out_err)` | Decode and transcribe an audio file (WAV/FLAC/MP3) | `pq3asr_status_t` |
| `pq3asr_transcribe_file_stream(model, audio_path, opts, cb, user_data, out_result, out_err)` | Decode and stream-transcribe an audio file | `pq3asr_status_t` |
| `pq3asr_load_audio_file(audio_path, out_pcm, out_num_frames, out_sample_rate, out_err)` | Decode and resample an audio file to mono 16 kHz `float32` PCM (free with `pq3asr_audio_free`) | `pq3asr_status_t` |
| `pq3asr_load_audio_bytes(data, data_size, out_pcm, out_num_frames, out_sample_rate, out_err)` | Decode and resample encoded audio bytes to mono 16 kHz `float32` PCM (free with `pq3asr_audio_free`) | `pq3asr_status_t` |
| `pq3asr_model_decode_audio_file(model, audio_path, out_pcm, out_num_frames, out_sample_rate, out_num_channels, out_err)` | Decode an audio file preserving channels using the model's audio CPU affinity (free with `pq3asr_audio_free`) | `pq3asr_status_t` |
| `pq3asr_model_decode_audio_bytes(model, data, data_size, out_pcm, out_num_frames, out_sample_rate, out_num_channels, out_err)` | Decode encoded audio bytes preserving channels using the model's audio CPU affinity (free with `pq3asr_audio_free`) | `pq3asr_status_t` |
| `pq3asr_audio_free(pcm)` | Free PCM buffer returned by audio helper functions | `void` |
| `pq3asr_supported_languages(out_count)` | Return static array of the supported language names | `const char* const*` |
| `pq3asr_stream_create(model, opts, out_stream, out_err)` | Create a native incremental streaming session | `pq3asr_status_t` |
| `pq3asr_stream_feed(stream, pcm, num_frames, num_channels, out_update, out_err)` | Feed `float32` PCM frames into a streaming session and receive an incremental `pq3asr_stream_update_t` | `pq3asr_status_t` |
| `pq3asr_stream_finish(stream, out_result, out_err)` | Flush trailing audio and return the final `pq3asr_result_t` | `pq3asr_status_t` |
| `pq3asr_stream_destroy(stream)` | Destroy a streaming session handle (`NULL` is a no-op) | `void` |
| `pq3asr_stream_update_free(update)` | Free strings allocated inside `pq3asr_stream_update_t` | `void` |
| `pq3asr_result_free(result)` | Free strings allocated inside `pq3asr_result_t` | `void` |
| `pq3asr_error_free(err)` | Free the message string inside `pq3asr_error_t` | `void` |

## Error codes

| Code | Meaning | What the caller should do |
| --- | --- | --- |
| `PQ3ASR_OK` | Success | Read `out_result` (or each element of `out_results`), then call `pq3asr_result_free` on each |
| `PQ3ASR_ERR_INVALID_ARG` | Invalid pointer, option, sample rate, channel, language, or missing/unencrypted/tampered `.pnpu` file | Fix inputs or verify `.pnpu` model files and free `out_err` |
| `PQ3ASR_ERR_UNSUPPORTED` | Unsupported feature or Runtime option requested | Remove unsupported setting and free `out_err` |
| `PQ3ASR_ERR_AUDIO_TOO_LONG` | Audio exceeds the 180 s offline limit | Split audio or use `pq3asr_stream_create` and free `out_err` |
| `PQ3ASR_ERR_MODEL_LOAD` | Runtime initialization or LMS authorization failure during model load | Check `sudo lms check` and device status, then free `out_err` |
| `PQ3ASR_ERR_BACKEND` | PNPU backend failure during inference | Check device activation (`sudo lms check`) and logs, then free `out_err` |
| `PQ3ASR_ERR_CANCELLED` | Stream callback returned non-zero | Free `out_result` and `out_err`; model remains usable |
| `PQ3ASR_ERR_INTERNAL` | Unexpected internal or allocation error | Free `out_err` and abort or recreate the handle |

## Threads and ownership

Input buffers (`pcm`, `inputs[i].pcm`, `opts->language`, `opts->prompt`) are borrowed only for the duration of the call; in `pq3asr_transcribe_batch`, `opts` applies to every item in `inputs`. Output strings in `pq3asr_result_t` (`text`, `language`, `finish_reason`: `"stop"`, `"length"`, or `"cancelled"`) and `pq3asr_error_t` (`message`) are owned by the caller and must be freed with `pq3asr_result_free` and `pq3asr_error_free`. For `pq3asr_transcribe_batch`, `out_results` must be a caller-allocated array of `num_inputs` `pq3asr_result_t` entries: on `PQ3ASR_OK`, call `pq3asr_result_free(&out_results[i])` for each `i` in `0 .. num_inputs - 1`; on error, the library frees any partial allocations so no element of `out_results` needs freeing (free only `out_err`). Strings returned by `pq3asr_version` and `pq3asr_supported_languages` have static lifetime and must not be freed.

Do not call `pq3asr_transcribe`, `pq3asr_transcribe_batch`, `pq3asr_transcribe_stream`, and `pq3asr_destroy` concurrently on the same `pq3asr_model_t*` handle without external synchronization. The stream callback runs synchronously on the calling thread's worker context; do not re-enter the model handle from inside the callback.

## Example

```c
#include <stdio.h>
#include "pandora_qwen3_asr.h"

int main(void) {
  pq3asr_load_options_t load_opts = pq3asr_default_load_options();
  load_opts.model_file = "models/targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu";
  load_opts.mmproj_file = "models/targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu";

  pq3asr_model_t* model = NULL;
  pq3asr_error_t err = {PQ3ASR_OK, NULL};
  if (pq3asr_create_ex(&load_opts, NULL, &model, &err) != PQ3ASR_OK) {
    fprintf(stderr, "load failed: %s\n", err.message ? err.message : "unknown");
    pq3asr_error_free(&err);
    return 1;
  }

  pq3asr_options_t opts = pq3asr_default_options();
  pq3asr_result_t res = {0};
  if (pq3asr_transcribe_file(model, "examples/assets/zh_short.wav", &opts, &res, &err) == PQ3ASR_OK) {
    printf("[%s] %s (%.2fs, %s)\n", res.language, res.text, res.duration_s, res.finish_reason);
    pq3asr_result_free(&res);
  } else {
    fprintf(stderr, "transcribe failed: %s\n", err.message ? err.message : "unknown");
    pq3asr_error_free(&err);
  }

  pq3asr_destroy(model);
  return 0;
}
```
