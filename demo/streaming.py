# SPDX-License-Identifier: Apache-2.0
"""CPU Silero VAD gating and rolling 8-second windowed segmentation for live ASR."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

SR = 16000
FRAME = 512  # 32 ms at 16 kHz (Silero VAD v5)
CONTEXT = 64
SPEECH_THRESHOLD = 0.50
SILENCE_THRESHOLD = 0.35
DEFAULT_INITIAL_S = 1.0
DEFAULT_REFRESH_S = 1.0
DEFAULT_QUIET_S = 0.576  # 18 frames (~576 ms)
DEFAULT_MAX_WINDOW_S = 8.0
DEFAULT_PREROLL_S = 0.256  # 8 frames (~256 ms)


class SileroVad:
    """Thin CPU-only ONNX Runtime wrapper for Silero VAD v5."""

    def __init__(self, path) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        self.session = ort.InferenceSession(
            str(path),
            options,
            providers=["CPUExecutionProvider"],
        )
        self._sr = np.array(SR, dtype=np.int64)
        self.reset()

    def reset(self) -> None:
        self.state = np.zeros((2, 1, 128), dtype=np.float32)
        self.context = np.zeros(CONTEXT, dtype=np.float32)

    def probability(self, frame: np.ndarray) -> float:
        audio = np.concatenate((self.context, np.asarray(frame, dtype=np.float32)))[None]
        prob, self.state = self.session.run(
            None,
            {"input": audio, "state": self.state, "sr": self._sr},
        )
        self.context = np.asarray(frame, dtype=np.float32)[-CONTEXT:].copy()
        return float(prob.reshape(-1)[0])


@dataclass
class Request:
    samples: np.ndarray
    start: float
    end: float
    final: bool
    reason: str
    overlap: bool = False


class Segmenter:
    """Consume every input frame in order; discard only VAD-classified idle silence.

    Matches examples/python/transcribe_realtime.py:
    - Silero VAD hysteresis (enter >= 0.50, stay >= 0.35)
    - Pre-roll (~256 ms) before speech onset
    - Periodic preview roughly every 1.0 s within an active speech segment
    - Commit final segment on end-of-speech silence (~576 ms) or 8.0 s window limit
    """

    def __init__(
        self,
        vad,
        initial_s: float = DEFAULT_INITIAL_S,
        refresh_s: float = DEFAULT_REFRESH_S,
        quiet_s: float = DEFAULT_QUIET_S,
        max_s: float = DEFAULT_MAX_WINDOW_S,
        preroll_s: float = DEFAULT_PREROLL_S,
    ) -> None:
        self.vad = vad
        self.initial = round(initial_s * SR)
        self.refresh = round(refresh_s * SR)
        self.quiet_limit = round(quiet_s * SR)
        self.maximum = round(max_s * SR)
        self.preroll_frames = max(1, round(preroll_s * SR / FRAME))
        self.reset()

    def reset(self) -> None:
        self.vad.reset()
        self.carry = np.zeros(0, dtype=np.float32)
        self.history: deque[np.ndarray] = deque(maxlen=self.preroll_frames)
        self.frames: list[np.ndarray] = []
        self.position = 0
        self.start = 0
        self.size = 0
        self.quiet = 0
        self.last_preview = 0
        self.speaking = False
        self.overlap = False
        self.probability = 0.0

    def _request(self, final: bool, reason: str) -> Request:
        return Request(
            np.concatenate(self.frames),
            self.start / SR,
            (self.start + self.size) / SR,
            final,
            reason,
            self.overlap,
        )

    def push(self, samples: np.ndarray):
        x = np.concatenate((self.carry, np.asarray(samples, dtype=np.float32)))
        n = len(x) // FRAME
        self.carry = x[n * FRAME :].copy()
        for i in range(n):
            frame = x[i * FRAME : (i + 1) * FRAME].copy()
            self.probability = self.vad.probability(frame)
            self.speaking = self.probability >= (
                SILENCE_THRESHOLD if self.speaking else SPEECH_THRESHOLD
            )
            self.position += FRAME
            if not self.frames:
                self.history.append(frame)
                if not self.speaking:
                    continue
                self.frames = list(self.history)
                self.size = len(self.frames) * FRAME
                self.start = self.position - self.size
                self.history.clear()
                self.quiet = 0
                self.last_preview = 0
            else:
                self.frames.append(frame)
                self.size += FRAME
            self.quiet = 0 if self.speaking else self.quiet + FRAME
            if self.quiet >= self.quiet_limit:
                yield self._request(True, "pause")
                self.history.extend(self.frames[-self.preroll_frames :])
                self.frames = []
                self.size = 0
                self.last_preview = 0
                self.quiet = 0
                self.overlap = False
            elif self.size >= self.maximum:
                yield self._request(True, "window")
                # Replay a small tail to preserve acoustic context across forced cuts.
                self.frames = self.frames[-self.preroll_frames :]
                self.size = len(self.frames) * FRAME
                self.start = self.position - self.size
                self.last_preview = 0
                self.overlap = True
            elif (not self.last_preview and self.size >= self.initial) or (
                self.last_preview and self.size - self.last_preview >= self.refresh
            ):
                yield self._request(False, "preview")
                self.last_preview = self.size

    def flush(self, reason: str = "end"):
        if self.carry.size:
            if self.frames:
                self.frames.append(self.carry)
                self.size += len(self.carry)
            else:
                padded = np.pad(self.carry, (0, FRAME - len(self.carry)))
                if self.vad.probability(padded) >= SPEECH_THRESHOLD:
                    self.frames = list(self.history) + [self.carry]
                    self.size = sum(len(f) for f in self.frames)
                    self.start = self.position - sum(len(f) for f in self.history)
            self.position += len(self.carry)
            self.carry = np.zeros(0, dtype=np.float32)
        if self.frames:
            yield self._request(True, reason)
            self.frames = []
            self.size = 0
        self.history.clear()
        self.overlap = False


def trim_overlap(previous: str, current: str) -> tuple[str, int]:
    """Bound exact overlap trimming to the short acoustic replay, retaining uncertain text."""
    for n in range(min(8, len(previous), len(current)), 3, -1):
        prefix = current[:n]
        cjk = sum("\u3400" <= c <= "\u9fff" or "\u3040" <= c <= "\u30ff" for c in prefix)
        if previous.endswith(prefix) and (len(prefix.split()) >= 2 or cjk == 4) and cjk <= 4:
            return current[n:].lstrip(), n
    return current, 0


__all__ = [
    "CONTEXT",
    "DEFAULT_INITIAL_S",
    "DEFAULT_MAX_WINDOW_S",
    "DEFAULT_PREROLL_S",
    "DEFAULT_QUIET_S",
    "DEFAULT_REFRESH_S",
    "FRAME",
    "SILENCE_THRESHOLD",
    "SPEECH_THRESHOLD",
    "SR",
    "Request",
    "Segmenter",
    "SileroVad",
    "trim_overlap",
]
