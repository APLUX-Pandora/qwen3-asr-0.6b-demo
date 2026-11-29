/* SPDX-License-Identifier: Apache-2.0 */
#ifndef PANDORA_QWEN3_ASR_H
#define PANDORA_QWEN3_ASR_H

#include <stddef.h>
#include <stdint.h>

#include "pandora_runtime.h"

#ifdef __cplusplus
extern "C" {
#endif

#if defined(__GNUC__) || defined(__clang__)
#define PQ3ASR_API __attribute__((visibility("default")))
#else
#define PQ3ASR_API
#endif

#define PQ3ASR_VERSION "1.0.0"
#define PQ3ASR_MAX_BATCH_SIZE 8

typedef struct pq3asr_model pq3asr_model_t;

typedef enum pq3asr_status {
  PQ3ASR_OK = 0,
  PQ3ASR_ERR_INVALID_ARG = 1,
  PQ3ASR_ERR_UNSUPPORTED = 2,
  PQ3ASR_ERR_AUDIO_TOO_LONG = 3,
  PQ3ASR_ERR_MODEL_LOAD = 4,
  PQ3ASR_ERR_BACKEND = 5,
  PQ3ASR_ERR_CANCELLED = 6,
  PQ3ASR_ERR_INTERNAL = 7,
} pq3asr_status_t;

typedef struct pq3asr_error {
  pq3asr_status_t code;
  char* message;
} pq3asr_error_t;

typedef struct pq3asr_audio_input {
  const float* pcm;
  size_t num_frames;
  uint32_t sample_rate;
  uint32_t num_channels;
} pq3asr_audio_input_t;

typedef struct pq3asr_options {
  const char* language;
  const char* prompt;
  int32_t channel;
  uint32_t max_new_tokens;
} pq3asr_options_t;

typedef struct pq3asr_result {
  char* text;
  char* language;
  double duration_s;
  char* finish_reason;
} pq3asr_result_t;

typedef int (*pq3asr_stream_cb_t)(const char* delta,
                                  const char* language,
                                  void* user_data);

PQ3ASR_API const char* pq3asr_version(void);

PQ3ASR_API pq3asr_options_t pq3asr_default_options(void);

PQ3ASR_API pq3asr_status_t pq3asr_create(const char* model_dir,
                                         pandora_runtime_t* runtime,
                                         pq3asr_model_t** out_model,
                                         pq3asr_error_t* out_err);

PQ3ASR_API void pq3asr_destroy(pq3asr_model_t* model);

PQ3ASR_API pq3asr_status_t pq3asr_transcribe(pq3asr_model_t* model,
                                             const float* pcm,
                                             size_t num_frames,
                                             uint32_t sample_rate,
                                             uint32_t num_channels,
                                             const pq3asr_options_t* opts,
                                             pq3asr_result_t* out_result,
                                             pq3asr_error_t* out_err);

PQ3ASR_API pq3asr_status_t pq3asr_transcribe_batch(pq3asr_model_t* model,
                                                   const pq3asr_audio_input_t* inputs,
                                                   size_t num_inputs,
                                                   const pq3asr_options_t* opts,
                                                   pq3asr_result_t* out_results,
                                                   pq3asr_error_t* out_err);

PQ3ASR_API pq3asr_status_t pq3asr_transcribe_stream(pq3asr_model_t* model,
                                                    const float* pcm,
                                                    size_t num_frames,
                                                    uint32_t sample_rate,
                                                    uint32_t num_channels,
                                                    const pq3asr_options_t* opts,
                                                    pq3asr_stream_cb_t cb,
                                                    void* user_data,
                                                    pq3asr_result_t* out_result,
                                                    pq3asr_error_t* out_err);

PQ3ASR_API const char* const* pq3asr_supported_languages(size_t* out_count);

PQ3ASR_API void pq3asr_result_free(pq3asr_result_t* result);
PQ3ASR_API void pq3asr_error_free(pq3asr_error_t* err);

#ifdef __cplusplus
}
#endif

#endif /* PANDORA_QWEN3_ASR_H */
