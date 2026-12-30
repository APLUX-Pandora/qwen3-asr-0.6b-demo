#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Single-clip transcription with one-shot or incremental decoded text output."""

from __future__ import annotations

import argparse
from pathlib import Path

from pandora_qwen3_asr import ASRModel

DEMO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_FILE = DEMO_ROOT / "models" / "targets" / "pnpu" / "Qwen3-ASR-0.6B-Q4_K_M.pnpu"
DEFAULT_MMPROJ_FILE = DEMO_ROOT / "models" / "targets" / "pnpu" / "mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu"
DEFAULT_AUDIO = DEMO_ROOT / "examples" / "assets" / "zh_short.wav"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transcribe a single audio clip (<= 180 s) in one-shot or streaming-output mode."
    )
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL_FILE, help="Encrypted .pnpu LM model file")
    parser.add_argument("--mmproj-file", type=Path, default=DEFAULT_MMPROJ_FILE, help="Encrypted .pnpu audio mmproj file")
    parser.add_argument("--load-threads", type=int, default=3, help="Parallel init threads (default: 3)")
    parser.add_argument("--no-async-init", action="store_true", help="Disable parallel PNPU initialization")
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO, help="Input audio file (<= 180 s)")
    parser.add_argument(
        "--stream",
        action="store_true",
        help="Print decoded text incrementally as tokens are generated (decoded output streaming)",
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
