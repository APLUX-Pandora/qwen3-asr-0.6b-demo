#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Sequential multi-clip transcription via transcribe_batch()."""

from __future__ import annotations

import argparse
from pathlib import Path

from pandora_qwen3_asr import ASRModel

DEMO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_FILE = DEMO_ROOT / "models" / "targets" / "pnpu" / "Qwen3-ASR-0.6B-Q4_K_M.pnpu"
DEFAULT_MMPROJ_FILE = DEMO_ROOT / "models" / "targets" / "pnpu" / "mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu"
DEFAULT_AUDIOS = [
    DEMO_ROOT / "examples" / "assets" / "zh_short.wav",
    DEMO_ROOT / "examples" / "assets" / "en_short.wav",
    DEMO_ROOT / "examples" / "assets" / "ja_short.wav",
    DEMO_ROOT / "examples" / "assets" / "yue_short.wav",
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            f"Transcribe up to {ASRModel.MAX_BATCH_SIZE} audio clips sequentially in one "
            "transcribe_batch() call and print results in input order."
        )
    )
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL_FILE, help="Encrypted .pnpu LM model file")
    parser.add_argument("--mmproj-file", type=Path, default=DEFAULT_MMPROJ_FILE, help="Encrypted .pnpu audio mmproj file")
    parser.add_argument("--load-threads", type=int, default=3, help="Parallel init threads (default: 3)")
    parser.add_argument("--no-async-init", action="store_true", help="Disable parallel PNPU initialization")
    parser.add_argument(
        "--audio",
        type=Path,
        nargs="+",
        default=DEFAULT_AUDIOS,
        help="One or more input audio files (<= 180 s each, up to 8 files)",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Language mode: auto (default, omit or 'auto') or one of Chinese, English, Cantonese, Japanese, Korean, French, German, Spanish",
    )
    args = parser.parse_args()

    with ASRModel.from_pretrained(
        args.model_file,
        mmproj_file=args.mmproj_file,
        async_init=not args.no_async_init,
        load_threads=args.load_threads,
    ) as model:
        results = model.transcribe_batch(args.audio, language=args.language)

    print(f"Batch size: {len(results)}")
    for idx, (audio_path, result) in enumerate(zip(args.audio, results), start=1):
        lang = result.language or "(unknown)"
        print(f"[{idx}] {audio_path.name} ({lang}, {result.duration_s:.2f}s): {result.text}")


if __name__ == "__main__":
    main()
