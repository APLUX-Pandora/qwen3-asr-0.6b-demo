#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Simulated realtime streaming transcription using PNPU native create_stream().

Reads an audio file at playback speed and feeds continuous chunks into
ASRModel.create_stream(). Unlike hard 8-second window cutting, the PNPU backend
maintains cached 8-second audio windows, locks stable prefix tokens in the LM KV cache
with trailing rollback stabilization, and performs automatic safe rollover so continuous
speech streams without dropping context.
"""

from __future__ import annotations

import argparse
import time
import wave
from pathlib import Path

import numpy as np
from pandora_qwen3_asr import ASRModel

DEMO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_FILE = DEMO_ROOT / "models" / "targets" / "pnpu" / "Qwen3-ASR-0.6B-Q4_K_M.pnpu"
DEFAULT_MMPROJ_FILE = DEMO_ROOT / "models" / "targets" / "pnpu" / "mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu"
DEFAULT_AUDIO = DEMO_ROOT / "examples" / "assets" / "long_audio.wav"


def _read_wav_float32(path: Path) -> tuple[np.ndarray, int]:
    """Read a PCM WAV file as float32 in [-1.0, 1.0] using stdlib wave."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw == 1:
        pcm = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sw == 2:
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif sw == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        padded = np.zeros((b.shape[0], 4), dtype=np.uint8)
        padded[:, 1:] = b
        pcm = padded.view("<i4").reshape(-1).astype(np.float32) / 2147483648.0
    elif sw == 4:
        pcm = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")
    if nch > 1:
        pcm = pcm.reshape(-1, nch)
    return pcm, sr


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Simulate realtime continuous streaming transcription via PNPU create_stream()."
    )
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL_FILE, help="Encrypted .pnpu LM model file")
    parser.add_argument("--mmproj-file", type=Path, default=DEFAULT_MMPROJ_FILE, help="Encrypted .pnpu audio mmproj file")
    parser.add_argument("--load-threads", type=int, default=3, help="Parallel init threads (default: 3)")
    parser.add_argument("--no-async-init", action="store_true", help="Disable parallel PNPU initialization")
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO, help="Input audio file")
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language mode: auto (default, omit or 'auto') or one of Chinese, English, Cantonese, Japanese, Korean, French, German, Spanish",
    )
    parser.add_argument(
        "--chunk-size-sec",
        type=float,
        default=2.0,
        help="Streaming decode interval in seconds (default: 2.0)",
    )
    parser.add_argument(
        "--unfixed-chunk-num",
        type=int,
        default=2,
        help="Cold-start chunks before prefix locking begins (default: 2)",
    )
    parser.add_argument(
        "--unfixed-token-num",
        type=int,
        default=5,
        help="Trailing tokens kept unfixed for rollback stabilization (default: 5)",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Playback pacing multiplier (1.0 = realtime, 0 = no sleep)",
    )
    args = parser.parse_args()

    if args.chunk_size_sec <= 0.0:
        parser.error("--chunk-size-sec must be > 0")
    if args.unfixed_chunk_num < 0:
        parser.error("--unfixed-chunk-num must be >= 0")
    if args.unfixed_token_num < 0:
        parser.error("--unfixed-token-num must be >= 0")
    if args.speed < 0.0:
        parser.error("--speed must be >= 0")

    wav, sr = _read_wav_float32(args.audio)
    total_sec = wav.shape[0] / float(sr)
    feed_step = max(1, round(args.chunk_size_sec * sr))

    print(
        f"Input: {args.audio.name} ({total_sec:.2f}s @ {sr} Hz) | "
        f"chunk={args.chunk_size_sec:.1f}s | unfixed_chunks={args.unfixed_chunk_num} | "
        f"unfixed_tokens={args.unfixed_token_num}"
    )

    with (
        ASRModel.from_pretrained(
            args.model_file,
            mmproj_file=args.mmproj_file,
            async_init=not args.no_async_init,
            load_threads=args.load_threads,
        ) as model,
        model.create_stream(
            sample_rate=sr,
            language=args.language,
            chunk_size_sec=args.chunk_size_sec,
            unfixed_chunk_num=args.unfixed_chunk_num,
            unfixed_token_num=args.unfixed_token_num,
        ) as stream,
    ):
        t0 = time.monotonic()
        for offset in range(0, wav.shape[0], feed_step):
            chunk = wav[offset : offset + feed_step]
            end_s = min(total_sec, (offset + chunk.shape[0]) / float(sr))
            if args.speed > 0.0:
                sleep_s = (t0 + end_s / args.speed) - time.monotonic()
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
            upd = stream.feed(chunk)
            print(f"[stream  {end_s:5.2f}s] {upd.text}")
        result = stream.finish()

    print("\n=== Final Transcription ===")
    print(f"Language: {result.language} | Duration: {result.duration_s:.2f}s")
    print(result.text)


if __name__ == "__main__":
    main()
