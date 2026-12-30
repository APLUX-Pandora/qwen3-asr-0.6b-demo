#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Multilingual automatic language detection and forced-language transcription."""

from __future__ import annotations

import argparse
from pathlib import Path

from pandora_qwen3_asr import ASRModel

DEMO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_FILE = DEMO_ROOT / "models" / "targets" / "pnpu" / "Qwen3-ASR-0.6B-Q4_K_M.pnpu"
DEFAULT_MMPROJ_FILE = DEMO_ROOT / "models" / "targets" / "pnpu" / "mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu"
ASSETS_DIR = DEMO_ROOT / "examples" / "assets"

DEFAULT_CLIPS: list[tuple[str, Path]] = [
    ("Chinese", ASSETS_DIR / "zh_short.wav"),
    ("English", ASSETS_DIR / "en_short.wav"),
    ("Japanese", ASSETS_DIR / "ja_short.wav"),
    ("Cantonese", ASSETS_DIR / "yue_short.wav"),
]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Demonstrate automatic language detection and forced language transcription."
    )
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL_FILE, help="Encrypted .pnpu LM model file")
    parser.add_argument("--mmproj-file", type=Path, default=DEFAULT_MMPROJ_FILE, help="Encrypted .pnpu audio mmproj file")
    parser.add_argument("--load-threads", type=int, default=3, help="Parallel init threads (default: 3)")
    parser.add_argument("--no-async-init", action="store_true", help="Disable parallel PNPU initialization")
    args = parser.parse_args()

    with ASRModel.from_pretrained(
        args.model_file,
        mmproj_file=args.mmproj_file,
        async_init=not args.no_async_init,
        load_threads=args.load_threads,
    ) as model:
        print("=== 1. Automatic language detection (language=None) ===")
        for label, path in DEFAULT_CLIPS:
            result = model.transcribe(path)
            print(f"[{label}] detected={result.language!r} ({result.duration_s:.2f}s)")
            print(f"  {result.text}")

        print("\n=== 2. Forced language (language='English') ===")
        en_path = DEFAULT_CLIPS[1][1]
        forced = model.transcribe(en_path, language="English")
        print(f"[English] forced={forced.language!r} ({forced.duration_s:.2f}s)")
        print(f"  {forced.text}")


if __name__ == "__main__":
    main()
