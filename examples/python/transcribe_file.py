#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-clip transcription with one-shot or incremental decoded text output."""

from __future__ import annotations

import argparse
from pathlib import Path

from pandora_qwen3_asr import SUPPORTED_LANGUAGES, ASRModel

DEMO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_DIR = DEMO_ROOT / "models"
DEFAULT_AUDIO = DEMO_ROOT / "examples" / "assets" / "zh_short.wav"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe a single audio clip (<= 20 s) in one-shot or streaming-output mode."
    )
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_DIR, help="Model directory")
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO, help="Input audio file (<= 20 s)")
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Print decoded text incrementally as tokens are generated (decoded output streaming)",
    )
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help=f"Language: auto (default) or one of: {', '.join(SUPPORTED_LANGUAGES)}",
    )
    args = parser.parse_args()

    with ASRModel.from_pretrained(args.model) as model:
        if args.stream:
            print("Streaming decoded text: ", end="", flush=True)
            with model.transcribe_stream(args.audio, language=args.language) as stream:
                for update in stream:
                    print(update.delta, end="", flush=True)
                print()
                result = stream.result
            assert result is not None
            print(f"Language: {result.language or '(unknown)'}")
            print(f"Duration: {result.duration_s:.2f}s")
        else:
            result = model.transcribe(args.audio, language=args.language)
            print(f"Language: {result.language or '(unknown)'}")
            print(f"Duration: {result.duration_s:.2f}s")
            print(f"Text:     {result.text}")


if __name__ == "__main__":
    main()
