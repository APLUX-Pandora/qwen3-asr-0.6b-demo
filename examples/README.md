# Examples

## Overview

| Example | What it shows |
| --- | --- |
| [python/transcribe_file.py](python/transcribe_file.py) | Single-clip transcription with one-shot or incremental decoded-text streaming (`--stream`) |
| [python/transcribe_batch.py](python/transcribe_batch.py) | Sequential multi-clip transcription (up to 8 clips) via `transcribe_batch()`, returning results in input order |
| [python/long_audio.py](python/long_audio.py) | Application-level chunking of audio longer than 20 seconds at low-energy boundaries |
| [python/transcribe_realtime.py](python/transcribe_realtime.py) | Simulated realtime transcription with CPU Silero VAD gating, ~1 s windowed previews, and <= 8 s commit windows |
| [python/multilingual.py](python/multilingual.py) | Automatic language detection across Chinese, English, Japanese, and Cantonese, plus forced language transcription |
| [python/context_prompt.py](python/context_prompt.py) | Guiding proper-noun recognition with `prompt=` (instead of `hotwords`, which Qwen3-ASR does not support) |

Sample audio and VAD model sources and open licenses are documented in [assets/ATTRIBUTION.md](assets/ATTRIBUTION.md).

## Before you run

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model). Run every command from the Demo root in the activated environment. Stop the Web Demo first; examples and the Web Demo share the NPU.

## Python examples

### transcribe_file.py

Transcribe a single audio clip (<= 20 s) in one-shot mode, or switch to incremental decoded-text output with `--stream` (note: `--stream` streams decoded tokens as they are generated after encoding the clip, not live microphone streaming).

```bash
python examples/python/transcribe_file.py
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--model` | `models` | Model directory |
| `--audio` | `examples/assets/zh_short.wav` | Input audio file (<= 20 s) |
| `--stream` | off | Print decoded text incrementally via `transcribe_stream()` |
| `--language` | `None` (`auto`) | Language name or `auto` for automatic detection (see [Reference](#reference)) |

Output (one-shot):

```text
Language: Chinese
Duration: 4.20s
Text:     甚至出现交易几乎停滞的情况。
```

Output (`--stream`):

```bash
python examples/python/transcribe_file.py --stream
```

```text
Streaming decoded text: 甚至出现交易几乎停滞的情况。
Language: Chinese
Duration: 4.20s
```

### transcribe_batch.py

Transcribe multiple audio clips (up to 8) in a single `transcribe_batch()` call and print each result in input order. `transcribe_batch()` is a sequential convenience API that validates all inputs up front and runs each clip one by one in the same session; it does not perform parallel batched execution or increase throughput over calling `transcribe()` in a loop.

```bash
python examples/python/transcribe_batch.py
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--model` | `models` | Model directory |
| `--audio` | `zh_short.wav en_short.wav ja_short.wav yue_short.wav` | One or more input audio files (<= 20 s each, up to 8) |
| `--language` | `None` (`auto`) | Language name or `auto` for automatic detection (see [Reference](#reference)) |

Output:

```text
Batch size: 4
[1] zh_short.wav (Chinese, 4.20s): 甚至出现交易几乎停滞的情况。
[2] en_short.wav (English, 11.00s): And so, my fellow Americans, ask not what your country can do for you; ask what you can do for your country.
[3] ja_short.wav (Japanese, 7.20s): うちの中学は弁当制で持って行けない場合は五十円の学校販売のパンを買う。
[4] yue_short.wav (Cantonese, 5.15s): 呢幾個字都表達唔到我想講嘅意思。
```

### long_audio.py

Transcribe audio longer than 20 seconds in application code by searching near each 18-second boundary (+/- 2 s) for the lowest-energy 100 ms window, splitting without overlap, transcribing each chunk, and concatenating the results.

```bash
python examples/python/long_audio.py
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--model` | `models` | Model directory |
| `--audio` | `examples/assets/long_audio.wav` | Input audio file (any length) |
| `--max-chunk-sec` | `18.0` | Target chunk length before searching for a low-energy boundary |
| `--language` | `None` (`auto`) | Language name or `auto` for automatic detection (see [Reference](#reference)) |

Output:

```text
Input audio: 26.45s -> split into 2 chunks
[Chunk 1 @  0.00s, 18.47s, English] Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people. And so, my fellow Americans.
[Chunk 2 @ 18.47s,  7.99s, English] Ask not what your country can do for you, ask what you can do for your country.

=== Merged Transcription ===
Languages: English
Oh yeah, yeah. He wasn't even that big when I started listening to him, but and his solo music didn't do overly well, but he did very well when he started writing for other people. And so, my fellow Americans. Ask not what your country can do for you, ask what you can do for your country.
```

### transcribe_realtime.py

Simulate realtime transcription by reading audio at playback speed with CPU-side Silero VAD (`examples/assets/silero_vad.onnx`) gating so silence is never sent to the NPU. Within each active speech segment, accumulated audio (<= 8 s window) is transcribed roughly every 1 second for preview output and committed when speech ends or the window reaches 8 seconds.

```bash
python examples/python/transcribe_realtime.py
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--model` | `models` | Model directory |
| `--audio` | `examples/assets/long_audio.wav` | Input audio file |
| `--vad-model` | `examples/assets/silero_vad.onnx` | Silero VAD ONNX model path |
| `--language` | `None` (`auto`) | Language name or `auto` for automatic detection (see [Reference](#reference)) |
| `--max-window-sec` | `8.0` | Maximum speech window in seconds before committing |
| `--preview-interval-sec` | `1.0` | Interval in seconds between preview updates |
| `--speed` | `1.0` | Playback pacing multiplier (`1.0` = realtime, `0` = no sleep) |

Output:

```text
Input: long_audio.wav (26.45s) | window <= 8.0s | preview every 1.0s
[preview  0.19s- 1.22s] 嗯哼，哦。
[preview  0.19s- 2.21s] Mhm. Oh yeah, yeah.
[preview  0.19s- 3.20s] Mhm. Oh yeah, yeah, he wasn't even that.
[preview  0.19s- 4.19s] Mhm. Oh yeah, yeah, he wasn't even that big when I.
[preview  0.19s- 5.22s] Hmm. Oh, yeah, yeah, he wasn't even that big when I started listening to.
[final   #1  0.19s- 6.08s (vad-end)] Mhm. Oh yeah, yeah, he wasn't even that big when I started listening to him.
[preview  6.08s- 7.10s] But and his.
[preview  6.08s- 8.10s] But and his solo music.
[preview  6.08s- 9.09s] But and his solo music didn't do.
[preview  6.08s-10.08s] But and his solo music didn't do overly.
[preview  6.08s-11.10s] But and his solo music didn't do overly well.
[preview  6.08s-12.10s] But and his solo music didn't do overly well, but he did very.
[preview  6.08s-13.09s] But and his solo music didn't do overly well, but he did very well when he.
[final   #2  6.08s-14.08s (window)] But and his solo music didn't do overly well, but he did very well when he started writing for other.
[preview 14.08s-15.10s] People.
[final   #3 14.08s-15.20s (vad-end)] People.
[preview 15.52s-16.54s] And so my.
[preview 15.52s-17.54s] And so, my fellow Americans.
[final   #4 15.52s-18.37s (vad-end)] And so, my fellow Americans.
[preview 18.50s-19.52s] Ask.
[final   #5 18.50s-20.42s (vad-end)] Ask not.
[preview 20.61s-21.63s] What your country.
[preview 20.61s-22.62s] What your country can do for you.
[preview 20.61s-23.62s] What your country can do for you.
[preview 20.61s-24.61s] What your country can do for you, ask what you.
[preview 20.61s-25.63s] What your country can do for you, ask what you can do for your country.
[final   #6 20.61s-26.45s (eof)] What your country can do for you, ask what you can do for your country.

=== Committed Transcription ===
Segments: 6 | Silence skipped: 1.95s (7.4%)
Mhm. Oh yeah, yeah, he wasn't even that big when I started listening to him. But and his solo music didn't do overly well, but he did very well when he started writing for other. People. And so, my fellow Americans. Ask not. What your country can do for you, ask what you can do for your country.
```

### multilingual.py

Demonstrate automatic language detection (`language=None`) on Chinese, English, Japanese, and Cantonese clips, followed by forced language transcription (`language="English"`).

```bash
python examples/python/multilingual.py
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--model` | `models` | Model directory |

Output:

```text
=== 1. Automatic language detection (language=None) ===
[Chinese] detected='Chinese' (4.20s)
  甚至出现交易几乎停滞的情况。
[English] detected='English' (11.00s)
  And so, my fellow Americans, ask not what your country can do for you; ask what you can do for your country.
[Japanese] detected='Japanese' (7.20s)
  うちの中学は弁当制で持って行けない場合は五十円の学校販売のパンを買う。
[Cantonese] detected='Cantonese' (5.15s)
  呢幾個字都表達唔到我想講嘅意思。

=== 2. Forced language (language='English') ===
[English] forced='English' (11.00s)
  And so, my fellow Americans, ask not what your country can do for you; ask what you can do for your country.
```

### context_prompt.py

Compare transcription with and without a system context prompt (`prompt=`) on audio containing a proper noun. Qwen3-ASR does not provide a dedicated `hotwords` API; passing proper nouns or domain vocabulary via `prompt=` guides recognition.

```bash
python examples/python/context_prompt.py
```

| Option | Default | Purpose |
| --- | --- | --- |
| `--model` | `models` | Model directory |
| `--audio` | `examples/assets/prompt_terms.wav` | Audio containing proper nouns or domain terms |
| `--prompt` | `"Hester Prynne"` | Context prompt text |

Output:

```text
=== Without prompt ===
Language: English
Text:     Yet these thoughts affected Hester Prynne less with hope than apprehension.

=== With prompt ('Hester Prynne') ===
Language: English
Text:     Yet these thoughts affected Hester Prynne less with hope than apprehension.
```

## Reference

Supported values for `--language` / `language=` (case-insensitive). Omitting `--language` (Python `language=None`) and passing `--language auto` (Python `language="auto"`) both enable automatic language detection:

| Value | Mode | Meaning |
| --- | --- | --- |
| omitted / `auto` | Auto | Automatic language detection (default) |
| `Chinese` | Forced | Mandarin Chinese |
| `English` | Forced | English |
| `Cantonese` | Forced | Cantonese |
| `Japanese` | Forced | Japanese |
| `Korean` | Forced | Korean |
| `French` | Forced | French |
| `German` | Forced | German |
| `Spanish` | Forced | Spanish |
