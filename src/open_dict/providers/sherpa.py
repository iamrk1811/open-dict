"""Local streaming provider (sherpa-onnx, streaming transducer models).

Fully on-device. Emits PARTIAL events as words are recognised and a FINAL
event when the engine detects the end of an utterance (a pause), using the
engine's built-in endpointing.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Iterable, Iterator
from pathlib import Path

from ..core.events import EventKind, TranscriptEvent, TranscriptionOptions
from ..core.provider import Provider
from ..errors import ProviderError
from .models import DEFAULT_MODEL, resolve_model

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000
DEFAULT_PAUSE = 0.6  # seconds of silence that end a sentence
PREROLL_SECONDS = 0.3  # audio re-fed after each endpoint reset (see transcribe_stream)


def _pick(model_dir: Path, prefix: str) -> str:
    """Pick the int8 variant when available (faster on CPU), else float."""
    for pattern in (f"{prefix}*.int8.onnx", f"{prefix}*.onnx"):
        matches = sorted(model_dir.glob(pattern))
        if matches:
            return str(matches[0])
    raise ProviderError(f"No '{prefix}*.onnx' file in model directory {model_dir}")


def _text(result) -> str:
    return (getattr(result, "text", result) or "").strip()


class SherpaProvider(Provider):
    name = "sherpa"

    def __init__(self) -> None:
        self._recognizers: dict[str, object] = {}

    def _recognizer(self, model: str | None, extra: dict):
        key = model or DEFAULT_MODEL
        if key in self._recognizers:
            return self._recognizers[key]
        try:
            import sherpa_onnx
        except ImportError as e:
            raise ProviderError(
                "The 'sherpa' provider needs sherpa-onnx. "
                "Install it with: pip install 'open-dict[live]'"
            ) from e

        model_dir = resolve_model(key)
        if model_dir is None:
            raise ProviderError(
                f"Model '{key}' not found. Download it with: open-dict models download {key}"
            )
        log.info("Loading sherpa-onnx model from %s", model_dir)
        try:
            rec = sherpa_onnx.OnlineRecognizer.from_transducer(
                tokens=str(model_dir / "tokens.txt"),
                encoder=_pick(model_dir, "encoder"),
                decoder=_pick(model_dir, "decoder"),
                joiner=_pick(model_dir, "joiner"),
                num_threads=extra.get("num_threads", 2),
                sample_rate=SAMPLE_RATE,
                enable_endpoint_detection=True,
                rule1_min_trailing_silence=extra.get("rule1_silence", 2.4),
                rule2_min_trailing_silence=extra.get("rule2_silence", DEFAULT_PAUSE),
                rule3_min_utterance_length=extra.get("max_utterance", 20.0),
                decoding_method="greedy_search",
            )
        except ProviderError:
            raise
        except Exception as e:
            raise ProviderError(f"Failed to load model from {model_dir}: {e}") from e
        self._recognizers[key] = rec
        return rec

    def transcribe_stream(
        self, chunks: Iterable, options: TranscriptionOptions
    ) -> Iterator[TranscriptEvent]:
        import numpy as np

        rec = self._recognizer(options.model, options.extra)
        stream = rec.create_stream()

        # After an endpoint the engine resets its state, which discards whatever
        # audio was in flight and starves the model of context, clipping the first
        # word of the next utterance. Keep a short rolling window and re-feed it
        # after every reset.
        preroll_samples = int(options.extra.get("preroll", PREROLL_SECONDS) * SAMPLE_RATE)
        preroll: deque = deque()
        preroll_len = 0

        samples = 0  # total samples fed so far
        utt_start: float | None = None
        last = ""

        def drain() -> None:
            while rec.is_ready(stream):
                rec.decode_stream(stream)

        for chunk in chunks:
            stream.accept_waveform(SAMPLE_RATE, chunk)
            samples += len(chunk)
            preroll.append(chunk)
            preroll_len += len(chunk)
            while preroll_len - len(preroll[0]) >= preroll_samples:
                preroll_len -= len(preroll.popleft())
            drain()
            text = _text(rec.get_result(stream))
            now = samples / SAMPLE_RATE

            if text and utt_start is None:
                utt_start = now
            if rec.is_endpoint(stream):
                if text:
                    yield TranscriptEvent(EventKind.FINAL, text, utt_start, now)
                rec.reset(stream)
                for past in preroll:
                    stream.accept_waveform(SAMPLE_RATE, past)
                drain()
                utt_start, last = None, ""
            elif text and text != last:
                yield TranscriptEvent(EventKind.PARTIAL, text, utt_start, now)
                last = text

        # Source ended: pad with silence so the model can emit its last tokens, then flush.
        stream.accept_waveform(SAMPLE_RATE, np.zeros(int(0.5 * SAMPLE_RATE), dtype=np.float32))
        stream.input_finished()
        drain()
        text = _text(rec.get_result(stream))
        if text:
            yield TranscriptEvent(
                EventKind.FINAL, text, utt_start, samples / SAMPLE_RATE
            )
