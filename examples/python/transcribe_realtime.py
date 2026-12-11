#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Simulated realtime transcription using CPU Silero VAD gating and windowed ASR.

Reads an audio file at playback speed, runs Silero VAD (silero_vad.onnx) on CPU to
detect speech segments so silence is never sent to the NPU, emits periodic preview
transcriptions roughly every 1 second within an active speech segment (<= 8 s window),
and commits final text when the segment ends or reaches the 8-second window limit.
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf
from pandora_qwen3_asr import SUPPORTED_LANGUAGES, ASRModel

DEMO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = DEMO_ROOT / "models"
DEFAULT_AUDIO = DEMO_ROOT / "examples" / "assets" / "long_audio.wav"
DEFAULT_VAD_MODEL = DEMO_ROOT / "examples" / "assets" / "silero_vad.onnx"

VAD_SAMPLE_RATE = 16000
VAD_FRAME_SAMPLES = 512  # 32 ms at 16 kHz (Silero VAD v5)
VAD_CONTEXT_SAMPLES = 64


def _to_mono_16k(wav: np.ndarray, sr: int, channel: int | None = None) -> np.ndarray:
    """Convert waveform to mono float32 at 16 kHz with anti-aliased Kaiser-sinc resampling."""
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 2:
        num_ch = int(arr.shape[1])
        if channel is not None:
            if channel < 0 or channel >= num_ch:
                raise ValueError(f"channel {channel} out of range for {num_ch}-channel audio")
            arr = arr[:, channel]
        elif num_ch == 1:
            arr = arr[:, 0]
        elif num_ch == 2:
            arr = 0.5 * (arr[:, 0] + arr[:, 1])
        else:
            raise ValueError(
                f"audio has {num_ch} channels; pass an explicit channel index for >2 channels"
            )
    elif arr.ndim != 1:
        raise ValueError(f"expected 1D or 2D audio array, got shape {arr.shape}")
    if sr == VAD_SAMPLE_RATE or arr.size == 0:
        return np.ascontiguousarray(arr, dtype=np.float32)
    ratio = VAD_SAMPLE_RATE / float(sr)
    out_len = max(1, round(arr.shape[0] * ratio))
    cutoff = min(1.0, ratio)
    half_width = max(16, int(np.ceil(16.0 / cutoff)))
    centers = np.arange(out_len, dtype=np.float64) / ratio
    base = np.floor(centers).astype(np.int64)
    offsets = np.arange(-half_width, half_width + 1, dtype=np.int64)
    idx = base[:, None] + offsets[None, :]
    valid = (idx >= 0) & (idx < arr.shape[0])
    safe_idx = np.clip(idx, 0, arr.shape[0] - 1)
    dx = centers[:, None] - idx
    kernel = np.sinc(dx * cutoff) * cutoff
    win = np.where(
        np.abs(dx) <= half_width,
        np.i0(8.6 * np.sqrt(np.maximum(0.0, 1.0 - (dx / half_width) ** 2))) / np.i0(8.6),
        0.0,
    )
    weights = np.where(valid, kernel * win, 0.0)
    wsum = np.sum(weights, axis=1)
    out = np.sum(arr[safe_idx] * weights, axis=1) / np.where(wsum > 1e-12, wsum, 1.0)
    return np.ascontiguousarray(out.astype(np.float32))


class SileroVAD:
    """Thin CPU-only ONNX Runtime wrapper for Silero VAD v5."""

    def __init__(self, model_path: Path) -> None:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            str(model_path),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )
        self._sr = np.array(VAD_SAMPLE_RATE, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._context = np.zeros((1, VAD_CONTEXT_SAMPLES), dtype=np.float32)

    def prob(self, frame_512: np.ndarray) -> float:
        x = np.asarray(frame_512, dtype=np.float32).reshape(1, VAD_FRAME_SAMPLES)
        inp = np.concatenate([self._context, x], axis=1)
        out, state_n = self._session.run(
            None,
            {"input": inp, "state": self._state, "sr": self._sr},
        )
        self._state = state_n
        self._context = x[:, -VAD_CONTEXT_SAMPLES:]
        return float(out[0, 0])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate realtime VAD-gated transcription with 1 s previews and <= 8 s windows."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_DIR, help="ASR model directory")
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO, help="Input audio file")
    parser.add_argument("--vad-model", type=Path, default=DEFAULT_VAD_MODEL, help="Silero VAD ONNX model")
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help=f"Language: auto (default) or one of: {', '.join(SUPPORTED_LANGUAGES)}",
    )
    parser.add_argument(
        "--max-window-sec",
        type=float,
        default=8.0,
        help="Maximum speech window in seconds before committing (default: 8.0)",
    )
    parser.add_argument(
        "--preview-interval-sec",
        type=float,
        default=1.0,
        help="Interval in seconds between preview updates within a segment (default: 1.0)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback pacing multiplier (1.0 = realtime, 0 = no sleep)",
    )
    args = parser.parse_args()

    if not (1.0 <= args.max_window_sec <= 20.0):
        parser.error("--max-window-sec must be in [1.0, 20.0]")
    if args.preview_interval_sec <= 0.0:
        parser.error("--preview-interval-sec must be > 0")
    if args.speed < 0.0:
        parser.error("--speed must be >= 0")

    raw_wav, raw_sr = sf.read(str(args.audio), dtype="float32", always_2d=False)
    wav = _to_mono_16k(raw_wav, raw_sr)
    total_sec = wav.shape[0] / float(VAD_SAMPLE_RATE)

    vad = SileroVAD(args.vad_model)
    speech_threshold = 0.50
    silence_threshold = 0.35
    pre_roll_frames = 8       # ~256 ms
    end_silence_frames = 18   # ~576 ms
    max_window_samples = int(args.max_window_sec * VAD_SAMPLE_RATE)
    preview_step_samples = max(VAD_FRAME_SAMPLES, int(args.preview_interval_sec * VAD_SAMPLE_RATE))

    pre_roll: deque[np.ndarray] = deque(maxlen=pre_roll_frames)
    seg_chunks: list[np.ndarray] = []
    seg_samples = 0
    seg_start_s = 0.0
    next_preview_samples = preview_step_samples
    in_speech = False
    silence_frames = 0
    skipped_silence_frames = 0
    total_frames = 0
    committed_texts: list[str] = []
    segment_index = 0

    print(
        f"Input: {args.audio.name} ({total_sec:.2f}s) | "
        f"window <= {args.max_window_sec:.1f}s | preview every {args.preview_interval_sec:.1f}s"
    )

    with ASRModel.from_pretrained(args.model) as model:
        t0 = time.monotonic()

        def flush_segment(reason: str, end_s: float) -> None:
            nonlocal seg_chunks, seg_samples, next_preview_samples, segment_index
            if seg_samples == 0:
                return
            pcm = np.concatenate(seg_chunks)
            res = model.transcribe(pcm, sample_rate=VAD_SAMPLE_RATE, language=args.language)
            segment_index += 1
            text = res.text.strip()
            print(f"[final   #{segment_index} {seg_start_s:5.2f}s-{end_s:5.2f}s ({reason})] {text}")
            if text:
                committed_texts.append(text)
            seg_chunks = []
            seg_samples = 0
            next_preview_samples = preview_step_samples

        for offset in range(0, wav.shape[0], VAD_FRAME_SAMPLES):
            frame = wav[offset : offset + VAD_FRAME_SAMPLES]
            if frame.shape[0] < VAD_FRAME_SAMPLES:
                frame = np.pad(frame, (0, VAD_FRAME_SAMPLES - frame.shape[0]), mode="constant")
            total_frames += 1
            frame_end_s = min(total_sec, (offset + VAD_FRAME_SAMPLES) / float(VAD_SAMPLE_RATE))

            if args.speed > 0.0:
                target_t = t0 + frame_end_s / args.speed
                sleep_s = target_t - time.monotonic()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)

            p = vad.prob(frame)

            if not in_speech:
                if p >= speech_threshold:
                    in_speech = True
                    silence_frames = 0
                    pre_samples = sum(c.shape[0] for c in pre_roll)
                    seg_start_s = max(0.0, (offset - pre_samples) / float(VAD_SAMPLE_RATE))
                    seg_chunks = list(pre_roll)
                    seg_chunks.append(frame)
                    seg_samples = pre_samples + frame.shape[0]
                    pre_roll.clear()
                    next_preview_samples = preview_step_samples
                else:
                    pre_roll.append(frame)
                    skipped_silence_frames += 1
                continue

            seg_chunks.append(frame)
            seg_samples += frame.shape[0]

            if p < silence_threshold:
                silence_frames += 1
            else:
                silence_frames = 0

            if seg_samples >= max_window_samples:
                flush_segment("window", frame_end_s)
                seg_start_s = frame_end_s
                silence_frames = 0
            elif silence_frames >= end_silence_frames:
                flush_segment("vad-end", frame_end_s)
                in_speech = False
                silence_frames = 0
            elif seg_samples >= next_preview_samples:
                pcm = np.concatenate(seg_chunks)
                res = model.transcribe(pcm, sample_rate=VAD_SAMPLE_RATE, language=args.language)
                print(f"[preview {seg_start_s:5.2f}s-{frame_end_s:5.2f}s] {res.text.strip()}")
                next_preview_samples += preview_step_samples

        if in_speech and seg_samples > 0:
            flush_segment("eof", total_sec)

    skipped_s = skipped_silence_frames * (VAD_FRAME_SAMPLES / float(VAD_SAMPLE_RATE))
    skipped_pct = (100.0 * skipped_silence_frames / total_frames) if total_frames else 0.0
    print("\n=== Committed Transcription ===")
    print(f"Segments: {segment_index} | Silence skipped: {skipped_s:.2f}s ({skipped_pct:.1f}%)")
    print(" ".join(committed_texts) if all(t.isascii() for t in committed_texts) else "".join(committed_texts))


if __name__ == "__main__":
    main()
