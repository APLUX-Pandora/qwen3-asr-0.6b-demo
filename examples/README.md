# Examples

Runnable Python examples for `pandora_qwen3_asr` on Qualcomm NPU (PNPU).

## Overview

| Example | What it shows |
| --- | --- |
| [python/01_transcribe_file.py](python/01_transcribe_file.py) | One-shot and streaming-output transcription of a single audio clip (`<= 180 s`) |
| [python/02_transcribe_batch.py](python/02_transcribe_batch.py) | Sequential batch transcription of 1–8 audio clips in one session |
| [python/03_multilingual.py](python/03_multilingual.py) | Automatic language detection and forced language transcription |
| [python/04_context_prompt.py](python/04_context_prompt.py) | Improving domain terminology recognition with a system context prompt |
| [python/05_long_audio.py](python/05_long_audio.py) | Long audio transcription via native incremental `create_stream()` |
| [python/06_transcribe_realtime.py](python/06_transcribe_realtime.py) | Real-time continuous streaming simulation via `create_stream()` |

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

Ensure the encrypted `.pnpu` files exist at:

- `models/targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu`
- `models/targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu`

## Python examples

### 01_transcribe_file.py

One-shot and streaming-output transcription of a single audio clip (`<= 180 s`).

```bash
python examples/python/01_transcribe_file.py \
  --model-file models/targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu \
  --mmproj-file models/targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu \
  --audio examples/assets/zh_short.wav
```

Output:

```text
Language: Chinese
Duration: 4.20s
Text:     甚至出现交易几乎停滞的情况。
```

### 02_transcribe_batch.py

Sequential batch transcription of 1–8 audio clips in one session.

```bash
python examples/python/02_transcribe_batch.py \
  --model-file models/targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu \
  --mmproj-file models/targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu \
  --audio examples/assets/zh_short.wav examples/assets/en_short.wav
```

Output:

```text
Batch size: 2
[1] zh_short.wav (Chinese, 4.20s): 甚至出现交易几乎停滞的情况。
[2] en_short.wav (English, 11.00s): And so, my fellow Americans, ask not what your country can do for you; ask what you can do for your country.
```

### 03_multilingual.py

Automatic language detection and forced language transcription.

```bash
python examples/python/03_multilingual.py \
  --model-file models/targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu \
  --mmproj-file models/targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu
```

Output:

```text
=== 1. Automatic language detection (language=None) ===
[Chinese] detected='Chinese' (4.20s)
  甚至出现交易几乎停滞的情况。
[English] detected='English' (11.00s)
  And so, my fellow Americans, ask not what your country can do for you; ask what you can do for your country.
[Japanese] detected='Japanese' (7.20s)
  うちの中学は弁当生で持っていない場合は50円の学校販売のパンを買う。
[Cantonese] detected='Cantonese' (5.15s)
  呢幾個字都表達唔到我想講嘅意思。

=== 2. Forced language (language='English') ===
[English] forced='English' (11.00s)
  And so, my fellow Americans, ask not what your country can do for you; ask what you can do for your country.
```

### 04_context_prompt.py

Improving domain terminology recognition with a system context prompt.

```bash
python examples/python/04_context_prompt.py \
  --model-file models/targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu \
  --mmproj-file models/targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu
```

Output:

```text
=== Without prompt ===
Language: English
Text:     Yet these thoughts affected Hester Pryne less with hope than apprehension.

=== With prompt ('Hester Prynne') ===
Language: English
Text:     Yet these thoughts affected Hester Prynne less with hope than apprehension.
```

### 05_long_audio.py

Long audio transcription via native incremental `create_stream()`.

```bash
python examples/python/05_long_audio.py \
  --model-file models/targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu \
  --mmproj-file models/targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu \
  --audio examples/assets/long_audio.wav
```

Output:

```text
Input audio: 26.45s @ 16000 Hz -> streaming in 14 chunks (2.0s each)
...
=== Final Transcription ===
Language: English
Duration: 26.45s
Hmm. Oh, yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people. And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.
```

### 06_transcribe_realtime.py

Real-time continuous streaming simulation via `create_stream()`.

```bash
python examples/python/06_transcribe_realtime.py \
  --model-file models/targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu \
  --mmproj-file models/targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu \
  --audio examples/assets/long_audio.wav
```

Output:

```text
Input: long_audio.wav (26.45s @ 16000 Hz) | chunk=2.0s | unfixed_chunks=2 | unfixed_tokens=5
...
=== Final Transcription ===
Language: English | Duration: 26.45s
Hmm. Oh, yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people. And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country.
```

## Reference

### Supported `--language` values

Omit `--language` or pass `--language auto` for **Auto** language detection. Otherwise pass any canonical language name or ISO-639-1 / BCP-47 alias below (case-insensitive):

| Canonical name | Accepted aliases |
| --- | --- |
| `Chinese` | `zh`, `zh-cn`, `zh-hans`, `zh-sg`, `cmn` |
| `English` | `en`, `en-us`, `en-gb` |
| `Cantonese` | `yue`, `zh-hk`, `zh-yue` |
| `Japanese` | `ja`, `ja-jp` |
| `Korean` | `ko`, `ko-kr` |
| `French` | `fr`, `fr-fr` |
| `German` | `de`, `de-de` |
| `Spanish` | `es`, `es-es` |
