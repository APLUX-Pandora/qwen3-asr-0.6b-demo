# Web Demo

Interactive speech recognition Web Demo backed by the Qwen3-ASR-0.6B Python SDK (`pandora_qwen3_asr`), with three tabs in the top bar: **Live**, **Multilingual**, and **Batch**.

## Prerequisites

Complete [Install](../README.md#1-install) and [Get the model](../README.md#2-get-the-model) from the Demo root.

## Start

From the Demo root in the activated environment:

```bash
bash demo/run.sh --port 8000
```

Open `http://<device-ip>:8000/` in a browser. Stop the server with `Ctrl+C`.

## Live (`/`)

- **Preview vs. transcription.** Playing a built-in video or local audio/video file is preview only and does not start transcription. Click **Transcribe** to start live recognition from the current position.
- **Explicit controls.** Click **Pause** to pause playback (or microphone capture) and transcription together while confirming received speech; click **Resume** to continue from the current position; click **Stop** to end the session or **Reset** to clear the transcript and return to the start.
- **Inputs.** Supports three built-in 10-minute videos (English, Japanese, Korean), local audio/video files, and live microphone capture (HTTPS or `localhost` required).
- **CPU VAD gating and language locking.** Silero VAD runs on CPU so idle silence is never sent to the NPU. Preview text refreshes roughly every 1 second and commits at speech pauses or 8 seconds. In **Auto** mode, the detected language is locked after the first confirmed segment; you can also choose any supported language manually before starting.
- **On-device metrics.** **Inference time (model)** and **Inference RTF (model)** measure pure on-device model execution time, excluding VAD, decoding, and resampling.

## Multilingual (`/multilingual`)

- **Built-in 7-language clips.** Includes one speech clip (≤ 20 s) each for Chinese, English, Japanese, Korean, French, German, and Spanish. Clicking a language sample loads it into the preview player without starting transcription.
- **Custom audio.** Click **Upload audio (≤ 20 s)** to preview and transcribe your own audio clip.
- **Language and metrics.** Choose **Auto** or one of the 7 languages (Chinese, English, Japanese, Korean, French, German, Spanish), then click **Transcribe** to view the detected language, transcript, model inference time, and model inference RTF.

## Batch (`/batch`)

- Transcribe up to 8 audio clips (≤ 20 s each) in a single SDK `transcribe_batch` call and view all results in order.
- Use the built-in 15-second FOSDEM speech sample (1–8 copies) or upload up to 8 local audio clips.
- Clips run **sequentially** in a single session (convenience API; does not increase throughput).

## Options

| Option | Default | Purpose |
| --- | --- | --- |
| `--port` | `8000` | HTTP port |
| `--host` | `0.0.0.0` | Bind address |
| `--model` / `--models` | `models` | Model directory containing `models.json` |
| `--vad-model` | `examples/assets/silero_vad.onnx` | Silero VAD ONNX model path |
| `--initial-s` | `1.0` | Seconds before first preview update (`0.32–8.0`) |
| `--refresh-s` | `1.0` | Seconds between subsequent preview updates (`0.32–8.0`) |
| `--max-window-s` | `8.0` | Maximum speech window before committing (`1.0–20.0`) |

See [Media attribution](../docs/MEDIA_ATTRIBUTION.md) for built-in video and audio sources and licenses. The service listens on the configured interface and has no built-in authentication.
