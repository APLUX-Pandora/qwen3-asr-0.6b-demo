# Web Demo

Interactive speech recognition Web Demo backed by the Qwen3-ASR-0.6B Python SDK (`pandora_qwen3_asr`), with three tabs in the top bar: **Live**, **Multilingual**, and **Batch**.

## Prerequisites

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model) from the Demo root.

## Start

From the Demo root in the activated environment:

```bash
bash demo/run.sh \
  --model-file models/targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu \
  --mmproj-file models/targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu \
  --port 8000
```

Open `http://<device-ip>:8000/` in a browser. Stop the server with `Ctrl+C`.

## Live (`/`)

- **Preview vs. transcription.** Playing a built-in video or local audio/video file is preview only and does not start transcription. Click **Transcribe** to start live recognition from the current position.
- **Explicit controls.** Click **Pause** to pause playback (or microphone capture) and transcription together while confirming received speech; click **Resume** to continue from the current position; click **Stop** to end the session or **Reset** to clear the transcript and return to the start.
- **Inputs.** Supports three built-in 10-minute videos (English, Japanese, Korean), local audio/video files, and live microphone capture (HTTPS or `localhost` required).
- **Native incremental streaming.** Uses `ASRModel.create_stream()` with 8-second audio window caching, prefix locking, and automatic context rollover so long videos and live microphones stream continuously without hard window cuts.
- **On-device metrics.** **Inference time (model)** and **Inference RTF (model)** measure pure on-device model execution time, excluding decoding and resampling.

## Multilingual (`/multilingual`)

- **Built-in 7-language clips.** Includes one speech clip each for Chinese, English, Japanese, Korean, French, German, and Spanish. Clicking a language sample loads it into the preview player without starting transcription.
- **Custom audio.** Click **Upload audio** to preview and transcribe your own audio clip.
- **Language and metrics.** Choose **Auto** or one of the supported languages, then click **Transcribe** to view the detected language, transcript, model inference time, and model inference RTF.

## Batch (`/batch`)

- Transcribe up to 8 audio clips in a single SDK `transcribe_batch` call and view all results in order.
- Use the built-in 15-second FOSDEM speech sample (1–8 copies) or upload up to 8 local audio clips.
- Clips run **sequentially** in a single session (convenience API; does not increase throughput).

## Options

| Option | Default | Purpose |
| --- | --- | --- |
| `--model-file` | *(required)* | Encrypted `.pnpu` LM model file |
| `--mmproj-file` | *(required)* | Encrypted `.pnpu` audio encoder file |
| `--load-threads` | `3` | Parallel initialization threads |
| `--no-async-init` | `false` | Disable parallel initialization (serial init) |
| `--port` | `8000` | HTTP port |
| `--host` | `0.0.0.0` | Bind address |
| `--vad-model` | `examples/assets/silero_vad.onnx` | Silero VAD ONNX model path |
| `--initial-s` | `1.0` | Seconds before first preview update (`0.32–8.0`) |
| `--refresh-s` | `1.0` | Seconds between subsequent preview updates (`0.32–8.0`) |
| `--max-window-s` | `8.0` | Maximum speech window before committing (`1.0–20.0`) |

See [Media attribution](../docs/MEDIA_ATTRIBUTION.md) for built-in video and audio sources and licenses. The service listens on the configured interface and has no built-in authentication.
