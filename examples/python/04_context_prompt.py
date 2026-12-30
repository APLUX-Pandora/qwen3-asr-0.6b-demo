#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Context prompting example (biasing proper nouns / domain terms via prompt=).

Qwen3-ASR does not have a dedicated hotwords API; pass proper nouns or domain vocabulary
through `prompt=` (system context) to guide recognition.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pandora_qwen3_asr import ASRModel

DEMO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_FILE = DEMO_ROOT / "models" / "targets" / "pnpu" / "Qwen3-ASR-0.6B-Q4_K_M.pnpu"
DEFAULT_MMPROJ_FILE = DEMO_ROOT / "models" / "targets" / "pnpu" / "mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu"
DEFAULT_AUDIO = DEMO_ROOT / "examples" / "assets" / "prompt_terms.wav"
DEFAULT_PROMPT = "Hester Prynne"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare transcription with and without a system context prompt."
    )
    parser.add_argument("--model-file", type=Path, default=DEFAULT_MODEL_FILE, help="Encrypted .pnpu LM model file")
    parser.add_argument("--mmproj-file", type=Path, default=DEFAULT_MMPROJ_FILE, help="Encrypted .pnpu audio mmproj file")
    parser.add_argument("--load-threads", type=int, default=3, help="Parallel init threads (default: 3)")
    parser.add_argument("--no-async-init", action="store_true", help="Disable parallel PNPU initialization")
    parser.add_argument("--audio", type=Path, default=DEFAULT_AUDIO, help="Audio containing proper nouns")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="Context prompt text")
    args = parser.parse_args()

    with ASRModel.from_pretrained(
        args.model_file,
        mmproj_file=args.mmproj_file,
        async_init=not args.no_async_init,
        load_threads=args.load_threads,
    ) as model:
        base = model.transcribe(args.audio)
        guided = model.transcribe(args.audio, prompt=args.prompt)

    print("=== Without prompt ===")
    print(f"Language: {base.language}")
    print(f"Text:     {base.text}")

    print(f"\n=== With prompt ({args.prompt!r}) ===")
    print(f"Language: {guided.language}")
    print(f"Text:     {guided.text}")


if __name__ == "__main__":
    main()
