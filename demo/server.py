#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audio/video playback transport and application segmentation over pandora_qwen3_asr."""
from __future__ import annotations

import argparse
import base64
import binascii
import json
import math
import re
import secrets
import threading
import time
import wave
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from inference import normalize_language, recognize, recognize_batch
from lifecycle import run_owned
from pandora_qwen3_asr import (
    MAX_BATCH_SIZE,
    SUPPORTED_LANGUAGES,
    ASRError,
    ASRModel,
)
from streaming import (
    DEFAULT_INITIAL_S,
    DEFAULT_MAX_WINDOW_S,
    DEFAULT_REFRESH_S,
    SR,
    Segmenter,
    SileroVad,
    trim_overlap,
)

ROOT = Path(__file__).resolve().parents[1]
MAX_SAMPLES = 20 * SR  # 20.0 s single-clip limit for Qwen3-ASR-0.6B
MIN_SAMPLES = 201
_SUPPORTED_LANG_SET = frozenset(SUPPORTED_LANGUAGES)


def preview_policy(initial_s: float, refresh_s: float, max_window_s: float = DEFAULT_MAX_WINDOW_S):
    values = {"initial_s": initial_s, "refresh_s": refresh_s}
    for name, value in values.items():
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0.32 <= value <= max_window_s
        ):
            raise ValueError(f"{name} must be a number between 0.32 and {max_window_s:g} seconds")
    return values


class Playback:
    def __init__(
        self,
        engine,
        vad,
        initial_s: float = DEFAULT_INITIAL_S,
        refresh_s: float = DEFAULT_REFRESH_S,
        *,
        max_window_s: float = DEFAULT_MAX_WINDOW_S,
        model_factory=None,
    ):
        self.engine = engine
        self.vad = vad
        self.model_factory = model_factory
        self.max_window_s = float(max_window_s)
        self.policy_options = preview_policy(initial_s, refresh_s, self.max_window_s)
        self.cv = threading.Condition()
        self.engine_lock = threading.Lock()
        self.batch_active = False
        self.batches: dict[str, tuple[int, dict]] = {}
        self.jobs: deque = deque()
        self.sid: str | None = None
        self.seq = 0
        self.accepting = False
        self.started = 0.0
        self.language_mode = "auto"
        self.selected_language: str | None = None
        self.locked_language: str | None = None
        self.version = 0
        self.closed = False
        self.state: dict = {
            "state": "ready",
            "model_status": "ready",
            "model_error": None,
            "segments": [],
            "partial": None,
            "received_s": 0.0,
            "processed_s": 0.0,
            "offset_s": 0.0,
            "pending_s": 0.0,
            "inferences": 0,
            "compute_s": 0.0,
            "audio_compute_s": 0.0,
            "last_compute_s": None,
            "last_audio_s": None,
            "first_text_s": None,
            "speech_probability": 0.0,
            "error": None,
            "preview_policy": dict(self.policy_options),
            "language_mode": "auto",
            "selected_language": None,
            "locked_language": None,
            "detected_language": None,
        }
        self.thread = threading.Thread(target=self.worker, daemon=False)
        self.thread.start()

    def changed(self):
        self.version += 1
        self.cv.notify_all()

    def snapshot(self):
        return dict(self.state, sid=self.sid, revision=self.version)

    def start(self, offset: float, overrides: dict | None = None, language: str | None = None):
        norm_lang = normalize_language(language)
        options = dict(self.policy_options, **(overrides or {}))
        options = preview_policy(options["initial_s"], options["refresh_s"], self.max_window_s)
        with self.cv:
            if self.closed:
                raise ValueError("Service is closing")
            if self.state["model_status"] != "ready":
                raise ValueError("Reload the model before starting another session")
            if self.batch_active:
                raise ValueError("Wait for batch transcription to finish")
            self.state.update(model_status="ready", model_error=None)
            self.sid = secrets.token_urlsafe(18)
            self.seq = 0
            self.accepting = True
            self.started = time.monotonic()
            self.language_mode = "manual" if norm_lang is not None else "auto"
            self.selected_language = norm_lang
            self.locked_language = norm_lang
            self.jobs.clear()
            self.state.update(
                state="running",
                segments=[],
                partial=None,
                received_s=0.0,
                processed_s=0.0,
                pending_s=0.0,
                offset_s=offset,
                inferences=0,
                compute_s=0.0,
                audio_compute_s=0.0,
                last_compute_s=None,
                last_audio_s=None,
                first_text_s=None,
                error=None,
                preview_policy=dict(options),
                language_mode=self.language_mode,
                selected_language=self.selected_language,
                locked_language=self.locked_language,
                detected_language=None,
            )
            self.jobs.append((self.sid, "start", options))
            self.changed()
            return self.snapshot()

    def model_failed(self, error):
        with self.cv:
            self.state.update(
                state="error",
                error=str(error),
                model_error=str(error),
                model_status="failed",
            )
            self.jobs.clear()
            self.accepting = False
            self.changed()

    def reload_model(self):
        with self.cv:
            if self.closed or self.model_factory is None:
                return 409, {"error": "Model reload is unavailable"}
            if self.state["model_status"] == "loading" or self.state["state"] in (
                "running",
                "paused",
            ):
                return 409, {"error": "Stop the active session before reloading the model"}
            if self.batch_active or not self.engine_lock.acquire(blocking=False):
                return 409, {"error": "Inference is still running"}
            self.engine_lock.release()
            self.sid = None
            self.accepting = False
            self.jobs.clear()
            self.state.update(model_status="loading", state="loading")
            self.jobs.append((self.sid, "reload", None))
            self.changed()
            return 202, self.snapshot()

    def audio(self, sid: str, seq: int, pcm: np.ndarray):
        with self.cv:
            if self.sid is None or sid != self.sid or not self.accepting:
                return 409, {"error": "This playback session is no longer accepting audio"}
            if seq < 0:
                return 400, {"error": "Invalid audio sequence"}
            if seq < self.seq:
                return 200, {"accepted": True, "duplicate": True, "next_seq": self.seq}
            if seq != self.seq:
                return 409, {"error": "Audio sequence gap", "next_seq": self.seq}
            if self.state["pending_s"] >= 30:
                return 429, {"error": "Audio backlog; retry this same chunk"}
            self.jobs.append((sid, "audio", pcm.copy()))
            self.seq += 1
            self.state["received_s"] += len(pcm) / SR
            self.state["pending_s"] += len(pcm) / SR
            self.cv.notify_all()
            return 200, {"accepted": True, "next_seq": self.seq}

    def control(self, sid: str | None, action: str):
        with self.cv:
            if self.sid is None or sid != self.sid:
                return 409, {"error": "Stale playback session"}
            if not self.accepting:
                return 409, {"error": "Session has ended"}
            if action in ("end", "stop"):
                self.accepting = False
            self.jobs.append((sid, action, None))
            self.cv.notify_all()
            return 200, {"accepted": True}

    def recognize(self, sid: str, request):
        with self.cv:
            if sid != self.sid:
                return
            effective_language = self.locked_language
        x = request.samples
        if len(x) < MIN_SAMPLES:
            x = np.pad(x, (0, MIN_SAMPLES - len(x)))
        assert len(x) <= MAX_SAMPLES
        with self.engine_lock:
            result = recognize(
                self.engine,
                x,
                language=effective_language,
                max_new_tokens=256,
            )
        elapsed = result.compute_s
        audio_s = len(x) / SR
        text = result.text.strip()
        detected_lang = result.language.strip() if result.language else ""
        with self.cv:
            if sid != self.sid or self.closed or self.state["model_status"] != "ready":
                return
            previous = self.state["segments"][-1]["text"] if self.state["segments"] else ""
            removed = 0
            if request.overlap:
                text, removed = trim_overlap(previous, text)
            if (
                request.final
                and self.language_mode == "auto"
                and self.locked_language is None
                and text
                and detected_lang in _SUPPORTED_LANG_SET
            ):
                self.locked_language = detected_lang
                self.state["locked_language"] = detected_lang
            if detected_lang:
                self.state["detected_language"] = detected_lang
            item = {
                "start": self.state["offset_s"] + request.start,
                "end": self.state["offset_s"] + request.end,
                "text": text,
                "language": detected_lang or self.locked_language or "",
                "reason": request.reason,
                "cap_hit": not result.is_complete,
                "finish_reason": result.finish_reason,
                "compute_s": elapsed,
                "audio_s": audio_s,
                "rtf": elapsed / audio_s if audio_s > 0 else 0.0,
                "overlap_trimmed_chars": removed,
            }
            self.state["inferences"] += 1
            self.state["compute_s"] += elapsed
            self.state["audio_compute_s"] += audio_s
            self.state["last_compute_s"] = elapsed
            self.state["last_audio_s"] = audio_s
            if text and self.state["first_text_s"] is None:
                self.state["first_text_s"] = time.monotonic() - self.started
            if request.final:
                if text or item["cap_hit"]:
                    self.state["segments"] = self.state["segments"] + [item]
                self.state["partial"] = None
            else:
                self.state["partial"] = item
            self.changed()

    def start_batch(self, clips: list[tuple[str, np.ndarray]], language: str | None = None):
        norm_lang = normalize_language(language)
        if not 1 <= len(clips) <= MAX_BATCH_SIZE:
            raise ValueError(f"Choose between 1 and {MAX_BATCH_SIZE} clips")
        with self.cv:
            status = self.state["model_status"]
            if status == "failed":
                return 503, {"error": "Reload the model in Live transcription, then retry"}
            if self.closed or status != "ready" or self.state["state"] in ("running", "paused"):
                return 409, {"error": "Stop playback or wait for the model to become ready"}
            if self.batch_active or self.engine_lock.locked():
                return 409, {"error": "Inference is already running. Retry when it finishes"}
            job = secrets.token_urlsafe(18)
            self.batch_active = True
            # Retain recent results so a disconnect while polling can recover.
            if len(self.batches) == 16:
                self.batches.pop(next(iter(self.batches)))
            self.batches[job] = (202, {"status": "running"})
            self.jobs.append((self.sid, "batch", (job, clips, norm_lang)))
            self.cv.notify_all()
            return 202, {"id": job}

    def run_batch(self, job: str, clips: list[tuple[str, np.ndarray]], language: str | None):
        code, response = 500, {"error": "Batch transcription failed. Try again"}
        try:
            names = [name for name, _ in clips]
            audio_items = [pcm.copy() for _, pcm in clips]
            with self.engine_lock:
                results, sdk_s = recognize_batch(
                    self.engine,
                    audio_items,
                    sample_rate=SR,
                    language=language,
                    max_new_tokens=256,
                )
            if len(results) != len(clips):
                raise RuntimeError("Unexpected SDK batch result count")
            durations = [pcm.size / SR for pcm in audio_items]
            total_audio_s = sum(durations)
            response = {
                "audio_s": durations[0],
                "total_audio_s": total_audio_s,
                "sdk_s": sdk_s,
                "throughput_rtf": sdk_s / total_audio_s if total_audio_s > 0 else 0.0,
                "sequential": True,
                "max_batch_size": MAX_BATCH_SIZE,
                "results": [
                    {
                        "stream": i,
                        "name": name,
                        "text": result.text,
                        "language": getattr(result, "language", "") or "",
                        "duration_s": dur,
                        "finish_reason": getattr(result, "finish_reason", "stop") or "stop",
                    }
                    for i, (name, dur, result) in enumerate(zip(names, durations, results), 1)
                ],
            }
            code = 200
            print(
                f"SDK batch (sequential): inputs={len(clips)} results={len(results)} "
                f"sdk_s={sdk_s:.6f} total_audio_s={total_audio_s:.6f}",
                flush=True,
            )
        except ASRError as error:
            self.model_failed(error)
            print(f"Batch inference failed: {error}", flush=True)
            code, response = 503, {"error": "Reload the model in Live transcription, then retry"}
        except (ValueError, RuntimeError) as error:
            print(f"Batch transcription failed: {error}", flush=True)
        finally:
            with self.cv:
                self.batches[job] = (code, response)
                self.batch_active = False

    def _is_pnpu(self) -> bool:
        return getattr(self.engine, "backend", None) == "pnpu"

    def worker(self):
        segmenter = None
        pnpu_stream = None
        pnpu_options: dict | None = None
        pnpu_committed = ""
        pnpu_last_text = ""
        pnpu_seg_start = 0.0
        pnpu_processed_s = 0.0

        def close_pnpu_stream():
            nonlocal pnpu_stream
            if pnpu_stream is not None:
                try:
                    pnpu_stream.close()
                except Exception:
                    pass
                pnpu_stream = None

        def open_pnpu_stream(options: dict | None):
            nonlocal pnpu_stream, pnpu_committed, pnpu_last_text, pnpu_seg_start
            close_pnpu_stream()
            with self.cv:
                effective_language = self.locked_language
            chunk_s = float((options or {}).get("refresh_s", DEFAULT_REFRESH_S))
            with self.engine_lock:
                pnpu_stream = self.engine.create_stream(
                    sample_rate=SR,
                    language=effective_language,
                    chunk_size_sec=chunk_s,
                )
            pnpu_committed = ""
            pnpu_last_text = ""
            pnpu_seg_start = pnpu_processed_s

        def apply_pnpu_update(
            sid: str,
            *,
            text: str,
            committed_text: str,
            detected_lang: str,
            elapsed: float,
            audio_s: float,
            is_final: bool,
            reason: str,
            finish_reason: str = "stop",
            cap_hit: bool = False,
            count_inference: bool = True,
        ):
            nonlocal pnpu_committed, pnpu_last_text, pnpu_seg_start
            full_text = text.strip()
            committed = committed_text.strip()
            with self.cv:
                if sid != self.sid or self.closed or self.state["model_status"] != "ready":
                    return
                if (
                    self.language_mode == "auto"
                    and self.locked_language is None
                    and detected_lang in _SUPPORTED_LANG_SET
                    and (is_final or committed)
                    and full_text
                ):
                    self.locked_language = detected_lang
                    self.state["locked_language"] = detected_lang
                if detected_lang:
                    self.state["detected_language"] = detected_lang

                lang_val = detected_lang or self.locked_language or ""
                offset = self.state["offset_s"]
                if count_inference:
                    self.state["inferences"] += 1
                    self.state["compute_s"] += elapsed
                    self.state["audio_compute_s"] += audio_s
                    self.state["last_compute_s"] = elapsed
                    self.state["last_audio_s"] = audio_s
                if full_text and self.state["first_text_s"] is None:
                    self.state["first_text_s"] = time.monotonic() - self.started

                if is_final:
                    final_tail = full_text
                    if pnpu_committed and full_text.startswith(pnpu_committed):
                        final_tail = full_text[len(pnpu_committed) :].strip()
                    elif pnpu_committed and full_text == pnpu_committed:
                        final_tail = ""
                    if final_tail or cap_hit:
                        item = {
                            "start": offset + pnpu_seg_start,
                            "end": offset + pnpu_processed_s,
                            "text": final_tail,
                            "language": lang_val,
                            "reason": reason,
                            "cap_hit": cap_hit,
                            "finish_reason": finish_reason,
                            "compute_s": elapsed,
                            "audio_s": audio_s,
                            "rtf": elapsed / audio_s if audio_s > 0 else 0.0,
                            "overlap_trimmed_chars": 0,
                        }
                        self.state["segments"] = self.state["segments"] + [item]
                    self.state["partial"] = None
                    pnpu_committed = full_text
                    pnpu_last_text = full_text
                    pnpu_seg_start = pnpu_processed_s
                else:
                    if committed and committed != pnpu_committed:
                        if pnpu_committed and committed.startswith(pnpu_committed):
                            new_seg_text = committed[len(pnpu_committed) :].strip()
                        else:
                            new_seg_text = committed
                        if new_seg_text:
                            seg_item = {
                                "start": offset + pnpu_seg_start,
                                "end": offset + pnpu_processed_s,
                                "text": new_seg_text,
                                "language": lang_val,
                                "reason": "commit",
                                "cap_hit": False,
                                "finish_reason": "stop",
                                "compute_s": elapsed,
                                "audio_s": audio_s,
                                "rtf": elapsed / audio_s if audio_s > 0 else 0.0,
                                "overlap_trimmed_chars": 0,
                            }
                            self.state["segments"] = self.state["segments"] + [seg_item]
                        pnpu_committed = committed
                        pnpu_seg_start = pnpu_processed_s

                    if committed and full_text.startswith(committed):
                        tail = full_text[len(committed) :].strip()
                    elif committed:
                        tail = ""
                    else:
                        tail = full_text

                    if tail:
                        self.state["partial"] = {
                            "start": offset + pnpu_seg_start,
                            "end": offset + pnpu_processed_s,
                            "text": tail,
                            "language": lang_val,
                            "reason": reason,
                            "cap_hit": False,
                            "finish_reason": "stop",
                            "compute_s": elapsed,
                            "audio_s": audio_s,
                            "rtf": elapsed / audio_s if audio_s > 0 else 0.0,
                            "overlap_trimmed_chars": 0,
                        }
                    else:
                        self.state["partial"] = None
                    pnpu_last_text = full_text
                self.changed()

        try:
            while True:
                with self.cv:
                    self.cv.wait_for(lambda: self.jobs or self.closed)
                    if self.closed:
                        return
                    sid, action, data = self.jobs.popleft()
                    if sid != self.sid:
                        continue
                try:
                    if action == "batch":
                        self.run_batch(*data)
                    elif action == "reload":
                        close_pnpu_stream()
                        with self.engine_lock:
                            if self.engine is not None:
                                self.engine.close()
                                self.engine = None
                            self.engine = self.model_factory()
                        segmenter = None
                        with self.cv:
                            self.state.update(
                                state="ready",
                                error=None,
                                model_error=None,
                                model_status="ready",
                            )
                            self.changed()
                    elif action == "start":
                        close_pnpu_stream()
                        pnpu_options = data
                        pnpu_processed_s = 0.0
                        if self._is_pnpu():
                            segmenter = None
                            open_pnpu_stream(data)
                        else:
                            segmenter = Segmenter(self.vad, max_s=self.max_window_s, **data)
                    elif action == "audio":
                        if pnpu_stream is not None:
                            chunk_s = len(data) / SR
                            t0 = time.monotonic()
                            with self.engine_lock:
                                update = pnpu_stream.feed(data)
                            elapsed = time.monotonic() - t0
                            pnpu_processed_s += chunk_s
                            with self.cv:
                                if sid == self.sid:
                                    self.state["pending_s"] = max(
                                        0.0,
                                        self.state["pending_s"] - chunk_s,
                                    )
                                    self.state["processed_s"] += chunk_s
                                    self.state["speech_probability"] = 1.0 if update.text else 0.0
                            text_changed = (
                                bool(update.delta)
                                or update.text.strip() != pnpu_last_text
                                or update.committed_text.strip() != pnpu_committed
                            )
                            if text_changed or elapsed >= 0.02:
                                apply_pnpu_update(
                                    sid,
                                    text=update.text,
                                    committed_text=update.committed_text,
                                    detected_lang=(update.language or "").strip(),
                                    elapsed=elapsed,
                                    audio_s=chunk_s,
                                    is_final=False,
                                    reason="stream",
                                    count_inference=text_changed or elapsed >= 0.02,
                                )
                            else:
                                with self.cv:
                                    if sid == self.sid:
                                        self.changed()
                        elif segmenter is not None:
                            for request in segmenter.push(data):
                                self.recognize(sid, request)
                            with self.cv:
                                if sid == self.sid:
                                    self.state["pending_s"] = max(
                                        0.0,
                                        self.state["pending_s"] - len(data) / SR,
                                    )
                                    self.state["processed_s"] += len(data) / SR
                                    self.state["speech_probability"] = segmenter.probability
                                    self.changed()
                    elif action in ("pause", "end", "stop"):
                        if pnpu_stream is not None:
                            t0 = time.monotonic()
                            try:
                                with self.engine_lock:
                                    result = pnpu_stream.finish()
                                elapsed = time.monotonic() - t0
                                apply_pnpu_update(
                                    sid,
                                    text=result.text,
                                    committed_text=result.text,
                                    detected_lang=(result.language or "").strip(),
                                    elapsed=elapsed,
                                    audio_s=max(0.0, pnpu_processed_s - pnpu_seg_start),
                                    is_final=True,
                                    reason=action,
                                    finish_reason=result.finish_reason,
                                    cap_hit=not result.is_complete,
                                    count_inference=True,
                                )
                            finally:
                                close_pnpu_stream()
                        elif segmenter is not None:
                            for request in segmenter.flush(action):
                                self.recognize(sid, request)
                        with self.cv:
                            if sid == self.sid and self.state["model_status"] == "ready":
                                self.state["state"] = {
                                    "pause": "paused",
                                    "end": "done",
                                    "stop": "stopped",
                                }[action]
                                self.changed()
                    elif action == "resume":
                        if self._is_pnpu() and pnpu_stream is None:
                            open_pnpu_stream(pnpu_options)
                        with self.cv:
                            if sid == self.sid and self.state["model_status"] == "ready":
                                self.state["state"] = "running"
                                self.changed()
                except Exception as error:
                    close_pnpu_stream()
                    with self.cv:
                        if sid == self.sid and self.state["model_status"] != "failed":
                            self.model_failed(error)
        finally:
            close_pnpu_stream()

    def close(self):
        with self.cv:
            self.closed = True
            self.accepting = False
            self.jobs.clear()
            self.cv.notify_all()
        self.thread.join()
        if self.model_factory is not None:
            with self.engine_lock:
                if self.engine is not None:
                    self.engine.close()
                    self.engine = None


MEDIA_DIR = ROOT / "demo/media"
MEDIA_CATALOG = json.loads((MEDIA_DIR / "catalog.json").read_text(encoding="utf-8"))
MULTILINGUAL_CATALOG = json.loads((MEDIA_DIR / "multilingual.json").read_text(encoding="utf-8"))
MULTILINGUAL_BY_ID = {item["id"]: item for item in MULTILINGUAL_CATALOG}
BATCH_SAMPLE = next(sample["batch_audio"] for sample in MEDIA_CATALOG if "batch_audio" in sample)
BUILTIN_MEDIA = {sample["url"]: "video/mp4" for sample in MEDIA_CATALOG}
BUILTIN_MEDIA[BATCH_SAMPLE["url"]] = "audio/wav"
for _item in MULTILINGUAL_CATALOG:
    BUILTIN_MEDIA[_item["url"]] = "audio/wav"


def load_batch_audio() -> np.ndarray | None:
    """Load the prepared <=20 s 16 kHz mono PCM16 WAV sample for batch transcription."""
    path = MEDIA_DIR / Path(BATCH_SAMPLE["url"]).name
    try:
        with wave.open(str(path), "rb") as audio:
            expected_samples = round((BATCH_SAMPLE["end_s"] - BATCH_SAMPLE["start_s"]) * SR)
            layout = (
                audio.getnchannels(),
                audio.getsampwidth(),
                audio.getframerate(),
                audio.getnframes(),
            )
            if layout != (1, 2, SR, expected_samples):
                raise ValueError("Expected the prepared mono 16 kHz PCM16 sample")
            pcm = np.frombuffer(audio.readframes(expected_samples), dtype="<i2").astype(np.float32) / 32768.0
            if pcm.size != expected_samples or pcm.size > MAX_SAMPLES:
                raise ValueError("Incomplete or oversized batch audio sample")
            return pcm
    except (OSError, EOFError, ValueError, wave.Error) as error:
        print(f"Batch audio unavailable: {error}", flush=True)
        return None


def load_multilingual_audio(sample_id: str) -> np.ndarray:
    """Load a built-in <=20 s 16 kHz mono PCM16 multilingual WAV sample."""
    entry = MULTILINGUAL_BY_ID.get(sample_id)
    if entry is None:
        raise ValueError(f"Unknown built-in multilingual sample: {sample_id}")
    rel = entry["url"].removeprefix("/media/")
    path = ROOT / "demo/media" / rel
    if not path.is_file():
        raise ValueError("Built-in multilingual sample audio is unavailable")
    with wave.open(str(path), "rb") as audio:
        if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (1, 2, SR):
            raise ValueError("Built-in sample must be 16 kHz mono PCM16 WAV")
        frames = audio.getnframes()
        pcm = np.frombuffer(audio.readframes(frames), dtype="<i2").astype(np.float32) / 32768.0
    if pcm.size < MIN_SAMPLES or pcm.size > MAX_SAMPLES:
        raise ValueError("Built-in sample exceeds the 20.0 s limit")
    return pcm


def decode_batch_clips(raw_clips) -> list[tuple[str, np.ndarray]]:
    """Decode 1-8 user-submitted base64 PCM16 clips (16 kHz mono, <= 20 s each)."""
    if not isinstance(raw_clips, list) or not 1 <= len(raw_clips) <= MAX_BATCH_SIZE:
        raise ValueError(f"Submit between 1 and {MAX_BATCH_SIZE} audio clips")
    decoded: list[tuple[str, np.ndarray]] = []
    for idx, entry in enumerate(raw_clips, 1):
        if not isinstance(entry, dict) or not isinstance(entry.get("pcm16_b64"), str):
            raise ValueError(f"Clip {idx} must include base64-encoded 16 kHz mono PCM16 audio")
        name = entry.get("name")
        if not isinstance(name, str) or not name.strip():
            name = f"Clip {idx}"
        try:
            raw = base64.b64decode(entry["pcm16_b64"], validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"Clip {idx} contains invalid base64 audio data") from exc
        if len(raw) % 2 != 0:
            raise ValueError(f"Clip {idx} PCM16 byte length must be even")
        pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if pcm.size < MIN_SAMPLES or pcm.size > MAX_SAMPLES:
            raise ValueError(f"Clip {idx} must be between 0.02 s and 20.0 s long")
        decoded.append((name.strip()[:120], pcm))
    return decoded


class Handler(BaseHTTPRequestHandler):
    timeout = 10

    def media(self, head_only: bool = False):
        route = urlsplit(self.path).path
        if route not in BUILTIN_MEDIA:
            self.send_error(404)
            return
        path = ROOT / "demo/media" / route.removeprefix("/media/")
        if not path.is_file():
            self.send_error(404, "Built-in media is not installed")
            return
        size = path.stat().st_size
        start, end, code = 0, size - 1, 200
        requested = None if head_only else self.headers.get("Range")
        if requested:
            match = re.fullmatch(r"bytes=(\d*)-(\d*)", requested.strip())
            if match and (match[1] or match[2]):
                if match[1]:
                    start = int(match[1])
                    end = min(int(match[2]), size - 1) if match[2] else size - 1
                else:
                    start = max(0, size - int(match[2]))
                code = 206
            if not match or not (match[1] or match[2]) or start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(code)
        self.send_header("Content-Type", BUILTIN_MEDIA[route])
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if code == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        if head_only:
            return
        try:
            with path.open("rb") as stream:
                stream.seek(start)
                remaining = end - start + 1
                while remaining:
                    block = stream.read(min(65536, remaining))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass

    def do_HEAD(self):
        if urlsplit(self.path).path in BUILTIN_MEDIA:
            return self.media(head_only=True)
        self.send_error(404)

    def reply(self, code: int, obj):
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def body(self, maximum: int) -> bytes:
        if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length", [])) > 1:
            self.close_connection = True
            raise ValueError("Ambiguous request body framing")
        size = int(self.headers.get("Content-Length", "0"))
        if size < 0 or size > maximum:
            self.close_connection = True
            raise ValueError("Request body exceeds its allowed size")
        data = self.rfile.read(size)
        if len(data) != size:
            raise ValueError("Incomplete request body")
        return data

    def do_GET(self):
        route = urlsplit(self.path).path
        app = self.server.app
        if route in BUILTIN_MEDIA:
            return self.media()
        if route == "/api/media":
            return self.reply(200, MEDIA_CATALOG)
        if route == "/api/multilingual":
            return self.reply(200, MULTILINGUAL_CATALOG)
        if route == "/api/batch":
            job = parse_qs(urlsplit(self.path).query).get("job", [""])[0]
            with app.cv:
                code, result = app.batches.get(
                    job,
                    (404, {"error": "Batch result expired. Start a new batch"}),
                )
            return self.reply(code, result)
        if route == "/api/health":
            with app.cv:
                model_status = app.state["model_status"]
                model_error = app.state["model_error"]
            return self.reply(
                200,
                {
                    "status": model_status,
                    "model_error": model_error,
                    "model_name": "Qwen3-ASR-0.6B",
                    "sample_rate": SR,
                    "max_samples": MAX_SAMPLES,
                    "max_window_s": app.max_window_s,
                    "max_batch_size": MAX_BATCH_SIZE,
                    "mode": "playback",
                    "preview_policy": app.policy_options,
                    "supported_languages": list(SUPPORTED_LANGUAGES),
                },
            )
        if route == "/api/state":
            with app.cv:
                return self.reply(200, app.snapshot())
        if route == "/api/events":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            revision = -1
            try:
                while not app.closed:
                    with app.cv:
                        app.cv.wait_for(lambda: app.version != revision or app.closed, timeout=10)
                        state = app.snapshot()
                        revision = app.version
                    self.wfile.write(
                        ("data: " + json.dumps(state, ensure_ascii=False) + "\n\n").encode("utf-8")
                    )
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            return
        if route == "/multi":
            self.send_response(302)
            self.send_header("Location", "/batch")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        files = {
            "/": ("index.html", "text/html; charset=utf-8"),
            "/multilingual": ("multilingual.html", "text/html; charset=utf-8"),
            "/batch": ("batch.html", "text/html; charset=utf-8"),
            "/static/multilingual.js": ("multilingual.js", "text/javascript"),
            "/static/batch.js": ("batch.js", "text/javascript"),
            "/static/style.css": ("style.css", "text/css"),
            "/static/app.js": ("app.js", "text/javascript"),
            "/static/pcm-worklet.js": ("pcm-worklet.js", "text/javascript"),
            "/static/logo.png": ("logo.png", "image/png"),
            "/static/fosdem-poster.jpg": ("fosdem-poster.jpg", "image/jpeg"),
            "/static/pandora-mark.svg": ("pandora-mark.svg", "image/svg+xml"),
        }
        if route not in files:
            return self.reply(404, {"error": "Not found"})
        name, kind = files[route]
        data = (ROOT / "demo/static" / name).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", kind)
        if route in ("/", "/multilingual", "/batch", "/static/app.js", "/static/multilingual.js", "/static/batch.js", "/static/style.css"):
            self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        app = self.server.app
        url = urlsplit(self.path)
        try:
            path = url.path
            query = parse_qs(url.query)
            if path == "/api/model/reload":
                code, result = app.reload_model()
                return self.reply(code, result)
            if path == "/api/session":
                obj = json.loads(self.body(4096))
                if not isinstance(obj, dict):
                    raise ValueError("Expected a JSON object")
                offset = float(obj.get("offset_s", 0))
                if not math.isfinite(offset) or offset < 0:
                    raise ValueError("Invalid playback offset")
                options = {name: obj[name] for name in ("initial_s", "refresh_s") if name in obj}
                result = app.start(offset, options, language=obj.get("language"))
                return self.reply(200, result)
            if path == "/api/audio":
                data = self.body(32000)
                if not data or len(data) % 2:
                    raise ValueError("Expected 16 kHz mono PCM16, at most one second")
                pcm = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
                code, result = app.audio(
                    query.get("sid", [""])[0],
                    int(query.get("seq", ["-1"])[0]),
                    pcm,
                )
                return self.reply(code, result)
            if path == "/api/control":
                obj = json.loads(self.body(4096))
                if not isinstance(obj, dict):
                    raise ValueError("Expected a JSON object")
                action = obj.get("action")
                if action not in ("pause", "resume", "end", "stop"):
                    raise ValueError("Invalid playback action")
                code, result = app.control(obj.get("sid"), action)
                return self.reply(code, result)
            if path == "/api/batch":
                # Up to 8 clips x 20s x 16kHz x 2 bytes base64 (~6.9 MiB max).
                raw_body = self.body(8 * 1024 * 1024)
                request = json.loads(raw_body)
                if not isinstance(request, dict):
                    raise ValueError("Expected a JSON object")
                language = request.get("language")
                if "clips" in request:
                    clips = decode_batch_clips(request["clips"])
                else:
                    count = request.get("count")
                    if type(count) is not int or not 1 <= count <= MAX_BATCH_SIZE:
                        raise ValueError(f"Choose a whole number from 1 to {MAX_BATCH_SIZE}")
                    if self.server.batch_audio is None:
                        return self.reply(503, {"error": "The sample audio is unavailable"})
                    clips = [(f"Clip {i}", self.server.batch_audio) for i in range(1, count + 1)]
                code, result = app.start_batch(clips, language=language)
                return self.reply(code, result)
            if path == "/api/transcribe":
                sample_id = query.get("sample", [None])[0]
                if sample_id is not None:
                    self.body(4096)
                    pcm = load_multilingual_audio(sample_id)
                else:
                    data = self.body(MAX_SAMPLES * 4)
                    if len(data) < MIN_SAMPLES * 4 or len(data) % 4:
                        raise ValueError(f"Expected {MIN_SAMPLES}..{MAX_SAMPLES} float32 samples")
                    pcm = np.frombuffer(data, dtype="<f4")
                    if not np.isfinite(pcm).all() or np.any(np.abs(pcm) > 1.0):
                        raise ValueError("Expected finite normalized audio in [-1, 1]")
                language = normalize_language(query.get("language", [None])[0])
                with app.cv:
                    busy = (
                        app.closed
                        or app.batch_active
                        or app.state["model_status"] != "ready"
                        or (app.sid and app.state["state"] not in ("done", "stopped", "error"))
                    )
                    if busy or not app.engine_lock.acquire(blocking=False):
                        return self.reply(409, {"error": "Playback engine is busy"})
                try:
                    result = recognize(app.engine, pcm, language=language, max_new_tokens=256)
                except Exception as error:
                    app.model_failed(error)
                    raise
                finally:
                    app.engine_lock.release()
                audio_s = len(pcm) / SR
                return self.reply(
                    200,
                    {
                        "text": result.text,
                        "language": result.language,
                        "audio_s": audio_s,
                        "elapsed_s": result.compute_s,
                        "rtf": result.compute_s / audio_s if audio_s > 0 else 0.0,
                        "cap_hit": not result.is_complete,
                        "finish_reason": result.finish_reason,
                    },
                )
            self.reply(404, {"error": "Not found"})
        except (ValueError, KeyError, TypeError) as error:
            self.reply(400, {"error": str(error)})
        except Exception as error:
            self.reply(500, {"error": str(error)})


class Server(ThreadingHTTPServer):
    daemon_threads = False
    block_on_close = True


def main():
    parser = argparse.ArgumentParser(description="Qwen3-ASR-0.6B Web Demo server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--model-file",
        required=True,
        help="Encrypted .pnpu LM model file (e.g. models/targets/pnpu/Qwen3-ASR-0.6B-Q4_K_M.pnpu)",
    )
    parser.add_argument(
        "--mmproj-file",
        required=True,
        help="Encrypted .pnpu audio encoder file (e.g. models/targets/pnpu/mmproj-Qwen3-ASR-0.6B-Q8_0.pnpu)",
    )
    parser.add_argument(
        "--load-threads",
        type=int,
        default=3,
        help="Parallel initialization threads for PNPU backend (default: 3)",
    )
    parser.add_argument(
        "--no-async-init",
        action="store_true",
        help="Disable parallel PNPU initialization (serial init)",
    )
    parser.add_argument(
        "--vad-model",
        default=None,
        help="Silero VAD ONNX file (default: examples/assets/silero_vad.onnx)",
    )
    parser.add_argument(
        "--initial-s",
        type=float,
        default=DEFAULT_INITIAL_S,
        help="Segment duration in seconds before the first provisional decode (default: 1.0)",
    )
    parser.add_argument(
        "--refresh-s",
        type=float,
        default=DEFAULT_REFRESH_S,
        help="Audio interval in seconds between subsequent provisional decodes (default: 1.0)",
    )
    parser.add_argument(
        "--max-window-s",
        type=float,
        default=DEFAULT_MAX_WINDOW_S,
        help="Maximum speech window in seconds before committing (default: 8.0)",
    )
    args = parser.parse_args()
    if not math.isfinite(args.max_window_s) or not 1.0 <= args.max_window_s <= 20.0:
        parser.error("--max-window-s must be finite and between 1.0 and 20.0 seconds")
    try:
        preview_policy(args.initial_s, args.refresh_s, args.max_window_s)
    except ValueError as error:
        parser.error(str(error))
    model_file = Path(args.model_file)
    mmproj_file = Path(args.mmproj_file)
    if not model_file.is_file():
        parser.error(f"Model file not found: {model_file}")
    if not mmproj_file.is_file():
        parser.error(f"Audio encoder file not found: {mmproj_file}")
    print(f"Backend: pnpu | LM: {model_file} | Audio encoder: {mmproj_file}", flush=True)

    def make_model():
        return ASRModel.from_pretrained(
            model_file,
            mmproj_file=mmproj_file,
            async_init=not args.no_async_init,
            load_threads=args.load_threads,
        )

    def serve(stopping):
        vad_path = Path(args.vad_model) if args.vad_model else ROOT / "examples/assets/silero_vad.onnx"
        vad = SileroVad(vad_path)
        batch_audio = load_batch_audio()
        with make_model() as engine:
            if stopping.is_set():
                return
            app = Playback(
                engine,
                vad,
                args.initial_s,
                args.refresh_s,
                max_window_s=args.max_window_s,
                model_factory=make_model,
            )
            server = None
            http = None
            try:
                server = Server((args.host, args.port), Handler)
                server.app = app
                server.batch_audio = batch_audio

                def accept():
                    try:
                        server.serve_forever(poll_interval=0.1)
                    finally:
                        stopping.set()

                http = threading.Thread(target=accept, name="qwen3-asr-http", daemon=False)
                http.start()
                print(f"Listening on http://{args.host}:{args.port}", flush=True)
                stopping.wait()
            finally:
                if http is not None and http.ident is not None:
                    server.shutdown()
                    http.join()
                app.close()
                if server is not None:
                    server.server_close()
        print(json.dumps({"model_closed": True}), flush=True)

    run_owned(serve)


if __name__ == "__main__":
    main()
