# C ABI

`sdk/include/pandora_qwen3_asr.h` · `sdk/lib/libpandora_qwen3_asr.so` · Loads Qwen3-ASR-0.6B model bundles and transcribes speech up to 20 seconds on Qualcomm NPU.

## Build and link

First install the Runtime wheel and SDK in your active environment (see [SDK installation](../sdk/README.md#install)).

From the Demo root, compile against the shipped header and library; the library carries its QNN runtime:

```bash
runtime_dir=$(python -c "import pathlib,pandora_runtime; print(pathlib.Path(pandora_runtime.__file__).parent)")
cc -std=c99 -I sdk/include your_app.c -L sdk/lib -L"$runtime_dir" -Wl,--no-as-needed -l:libpandora_runtime.so.5 -Wl,--as-needed -Wl,-rpath,"$runtime_dir" -l pandora_qwen3_asr -Wl,-rpath,'$ORIGIN/sdk/lib' -o your_app
```

## Lifecycle

```text
pq3asr_create -> pq3asr_transcribe / pq3asr_transcribe_batch / pq3asr_transcribe_stream -> pq3asr_result_free -> pq3asr_destroy
```

If `pq3asr_create` fails, `out_model` is set to `NULL`; release `out_err` with `pq3asr_error_free`. After a failed or cancelled `pq3asr_transcribe` or `pq3asr_transcribe_stream`, release `out_result` and `out_err` before retrying; the model handle remains valid for subsequent requests. For `pq3asr_transcribe_batch`, pass a caller-allocated array of `num_inputs` `pq3asr_result_t` entries as `out_results`: on `PQ3ASR_OK`, call `pq3asr_result_free` on each element; on error, no element needs freeing (release only `out_err`), and the model handle remains valid.

## Functions

| Function | Purpose | Returns |
| --- | --- | --- |
| `pq3asr_version()` | Return the SDK version string (`PQ3ASR_VERSION`) | `const char*` |
| `pq3asr_default_options()` | Return a `pq3asr_options_t` populated with default values (`language=NULL`, `prompt=NULL`, `channel=-1`, `max_new_tokens=0`) | `pq3asr_options_t` |
| `pq3asr_create(model_dir, runtime, out_model, out_err)` | Load a model directory using an optional `pandora_runtime_t*` (`NULL` uses defaults) | `pq3asr_status_t` |
| `pq3asr_destroy(model)` | Destroy a model handle (`NULL` is a no-op) | `void` |
| `pq3asr_transcribe(model, pcm, num_frames, sample_rate, num_channels, opts, out_result, out_err)` | Transcribe interleaved `float32` PCM audio (<= 20 s) | `pq3asr_status_t` |
| `pq3asr_transcribe_batch(model, inputs, num_inputs, opts, out_results, out_err)` | Sequential convenience API: transcribe 1–`PQ3ASR_MAX_BATCH_SIZE` (8) `pq3asr_audio_input_t` clips (<= 20 s each) one by one in the same session (does not increase throughput); `opts` applies to every item; fails the whole batch if any item is invalid. `out_results` must be a caller-allocated array of `num_inputs` `pq3asr_result_t`; on `PQ3ASR_OK` call `pq3asr_result_free` on each element; on error no element needs freeing | `pq3asr_status_t` |
| `pq3asr_transcribe_stream(model, pcm, num_frames, sample_rate, num_channels, opts, cb, user_data, out_result, out_err)` | Transcribe with incremental decoded-text callback (`cb` returns `0` to continue, non-zero to cancel) | `pq3asr_status_t` |
| `pq3asr_supported_languages(out_count)` | Return static array of the 8 tested language names | `const char* const*` |
| `pq3asr_result_free(result)` | Free strings allocated inside `pq3asr_result_t` | `void` |
| `pq3asr_error_free(err)` | Free the message string inside `pq3asr_error_t` | `void` |

## Error codes

| Code | Meaning | What the caller should do |
| --- | --- | --- |
| `PQ3ASR_OK` | Success | Read `out_result` (or each element of `out_results`), then call `pq3asr_result_free` on each |
| `PQ3ASR_ERR_INVALID_ARG` | Invalid pointer, option, sample rate, channel, or language | Fix inputs and free `out_err` |
| `PQ3ASR_ERR_UNSUPPORTED` | Unsupported feature requested | Remove unsupported setting and free `out_err` |
| `PQ3ASR_ERR_AUDIO_TOO_LONG` | Audio exceeds the 20-second limit | Split audio into <= 20 s chunks and free `out_err` |
| `PQ3ASR_ERR_MODEL_LOAD` | Missing files, invalid `models.json`, or SoC target mismatch | Verify model folder and SoC target, then free `out_err` |
| `PQ3ASR_ERR_BACKEND` | QNN or Genie backend failure | Check device activation (`sudo lms check`) and logs, then free `out_err` |
| `PQ3ASR_ERR_CANCELLED` | Stream callback returned non-zero | Free `out_result` and `out_err`; model remains usable |
| `PQ3ASR_ERR_INTERNAL` | Unexpected internal or allocation error | Free `out_err` and abort or recreate the handle |

## Threads and ownership

Input buffers (`pcm`, `inputs[i].pcm`, `opts->language`, `opts->prompt`) are borrowed only for the duration of the call; in `pq3asr_transcribe_batch`, `opts` applies to every item in `inputs`. Output strings in `pq3asr_result_t` (`text`, `language`, `finish_reason`: `"stop"`, `"length"`, or `"cancelled"`) and `pq3asr_error_t` (`message`) are owned by the caller and must be freed with `pq3asr_result_free` and `pq3asr_error_free`. For `pq3asr_transcribe_batch`, `out_results` must be a caller-allocated array of `num_inputs` `pq3asr_result_t` entries: on `PQ3ASR_OK`, call `pq3asr_result_free(&out_results[i])` for each `i` in `0 .. num_inputs - 1`; on error, the library frees any partial allocations so no element of `out_results` needs freeing (free only `out_err`). Strings returned by `pq3asr_version` and `pq3asr_supported_languages` have static lifetime and must not be freed.

Do not call `pq3asr_transcribe`, `pq3asr_transcribe_batch`, `pq3asr_transcribe_stream`, and `pq3asr_destroy` concurrently on the same `pq3asr_model_t*` handle without external synchronization. The stream callback runs synchronously on the Runtime worker thread while the call is in flight; do not re-enter the model handle from inside the callback.

## Example

```c
#include <stdio.h>
#include "pandora_qwen3_asr.h"

int main(void) {
  printf("SDK version: %s\n", pq3asr_version());
  pq3asr_model_t* model = NULL;
  pq3asr_error_t err = {0};
  if (pq3asr_create("models", NULL, &model, &err) != PQ3ASR_OK) {
    fprintf(stderr, "load failed: %s\n", err.message ? err.message : "unknown");
    pq3asr_error_free(&err);
    return 1;
  }
  pq3asr_destroy(model);
  return 0;
}
```
