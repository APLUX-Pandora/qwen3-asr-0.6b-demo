#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Long-audio transcription by splitting at low-energy boundaries near 20 seconds.

Application-level chunking following the official Qwen3-ASR split_audio_into_chunks()
strategy: search around the target boundary for the lowest-energy 100 ms window,
split without overlap or gaps, transcribe each chunk, and concatenate the results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from pandora_qwen3_asr import SUPPORTED_LANGUAGES, ASRModel

DEMO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = DEMO_ROOT / "models"
DEFAULT_AUDIO = DEMO_ROOT / "examples" / "assets" / "long_audio.wav"

MIN_CHUNK_SEC = 0.5


def split_audio_into_chunks(
    wav: np.ndarray,
    sr: int,
    max_chunk_sec: float = 18.0,
    search_expand_sec: float = 2.0,
    min_window_ms: float = 100.0,
) -> list[tuple[np.ndarray, float]]:
    """Split mono float32 audio near max_chunk_sec at the lowest-energy 100 ms window."""
    wav = np.asarray(wav, dtype=np.float32)
    if wav.ndim > 1:
        wav = np.mean(wav, axis=-1).astype(np.float32)

    total_len = int(wav.shape[0])
    if total_len / float(sr) <= max_chunk_sec:
        return [(wav, 0.0)]

    min_len = int(MIN_CHUNK_SEC * sr)
    max_len = max(min_len, int(max_chunk_sec * sr))
    expand = min(int(search_expand_sec * sr), max_len // 2)
    win = max(4, int((min_window_ms / 1000.0) * sr))

    chunks: list[tuple[np.ndarray, float]] = []
    start = 0
    offset_sec = 0.0

    while (total_len - start) > max_len:
        cut = start + max_len
        left = max(start + min_len, cut - expand)
        right = min(total_len, cut + expand)
        if right - left <= win:
            boundary = cut
        else:
            seg_abs = np.abs(wav[left:right])
            window_sums = np.convolve(seg_abs, np.ones(win, dtype=np.float32), mode="valid")
            min_candidates = np.flatnonzero(window_sums == float(np.min(window_sums)))
            target_pos = cut - left - win // 2
            min_pos = int(min_candidates[int(np.argmin(np.abs(min_candidates - target_pos)))])
            local = seg_abs[min_pos : min_pos + win]
            local_candidates = np.flatnonzero(local == float(np.min(local)))
            target_local = cut - (left + min_pos)
            local_pos = int(local_candidates[int(np.argmin(np.abs(local_candidates - target_local)))])
            boundary = left + min_pos + local_pos

        boundary = min(max(boundary, start + min_len), total_len)
        chunks.append((wav[start:boundary], offset_sec))
        offset_sec += (boundary - start) / float(sr)
        start = boundary

    if start < total_len:
        chunks.append((wav[start:total_len], offset_sec))
    padded: list[tuple[np.ndarray, float]] = []
    for chunk, off in chunks:
        if chunk.shape[0] < min_len:
            chunk = np.pad(chunk, (0, min_len - chunk.shape[0]), mode="constant").astype(np.float32)
        padded.append((chunk, off))
    return padded


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Split a long audio file (> 20 s) at low-energy boundaries and transcribe."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_DIR, help="Model directory")
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO, help="Long audio file")
    parser.add_argument(
        "--max-chunk-sec",
        type=float,
        default=18.0,
        help=(
            f"Target chunk length in seconds before searching for a low-energy boundary "
            f"({MIN_CHUNK_SEC} <= value <= 18.0)"
        ),
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help=f"Language: auto (default) or one of: {', '.join(SUPPORTED_LANGUAGES)}",
    )
    args = parser.parse_args()

    if not (MIN_CHUNK_SEC <= args.max_chunk_sec <= 18.0):
        parser.error(f"--max-chunk-sec must be in the range [{MIN_CHUNK_SEC}, 18.0]")

    wav, sr = sf.read(str(args.audio), dtype="float32", always_2d=False)
    total_sec = wav.shape[0] / float(sr)
    chunks = split_audio_into_chunks(wav, sr, max_chunk_sec=args.max_chunk_sec, search_expand_sec=2.0)
    print(f"Input audio: {total_sec:.2f}s -> split into {len(chunks)} chunks")

    texts: list[str] = []
    languages: list[str] = []
    with ASRModel.from_pretrained(args.model) as model:
        for idx, (chunk_wav, offset_s) in enumerate(chunks, start=1):
            res = model.transcribe(chunk_wav, sample_rate=sr, language=args.language)
            print(f"[Chunk {idx} @ {offset_s:5.2f}s, {res.duration_s:5.2f}s, {res.language}] {res.text}")
            if res.text:
                texts.append(res.text)
            if res.language and (not languages or languages[-1] != res.language):
                languages.append(res.language)

    print("\n=== Merged Transcription ===")
    print(f"Languages: {','.join(languages)}")
    print(" ".join(texts) if all(t.isascii() for t in texts) else "".join(texts))


if __name__ == "__main__":
    main()
