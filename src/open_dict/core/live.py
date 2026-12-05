"""Live dictation entry point."""

from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher
from collections import deque
from collections.abc import Iterable, Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

from ..errors import ProviderError
from ..providers.registry import get_provider
from .events import EventKind, TranscriptEvent, TranscriptionOptions
from .postprocess import format_event
from .provider import Provider

if TYPE_CHECKING:  # numpy is only needed for live dictation
    import numpy as np

    from ..audio.source import AudioSource

log = logging.getLogger(__name__)

DEFAULT_LIVE_PROVIDER = "sherpa"
SAMPLE_RATE = 16000
REFINE_LEAD_IN = 0.3  # seconds of audio kept before an utterance's start boundary
MIN_AGREEMENT = 0.4  # min word-level similarity between streaming and refined text
KEEP_SECONDS = 90.0  # how much recent audio the tee remembers for refinement


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _agrees(streaming: str, refined: str) -> bool:
    """Whisper can invent text on noise ("Thanks for watching"). The streaming
    engine heard the same audio, so refined text that shares almost nothing with
    it is treated as a hallucination."""
    a, b = _words(streaming), _words(refined)
    if not a or not b:
        return False
    return SequenceMatcher(None, a, b).ratio() >= MIN_AGREEMENT


class _AudioTee:
    """Passes chunks through unchanged while remembering recent audio by time."""

    def __init__(self, chunks: Iterable[np.ndarray]) -> None:
        self._chunks = chunks
        self._buf: deque[tuple[int, np.ndarray]] = deque()  # (start sample, chunk)
        self._total = 0

    def __iter__(self):
        for chunk in self._chunks:
            self._buf.append((self._total, chunk))
            self._total += len(chunk)
            while self._total - self._buf[0][0] > KEEP_SECONDS * SAMPLE_RATE:
                self._buf.popleft()
            yield chunk

    def slice(self, start_s: float, end_s: float) -> np.ndarray:
        import numpy as np

        a, b = int(start_s * SAMPLE_RATE), int(end_s * SAMPLE_RATE)
        parts = []
        for offset, chunk in self._buf:
            lo, hi = max(a, offset), min(b, offset + len(chunk))
            if lo < hi:
                parts.append(chunk[lo - offset : hi - offset])
        return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)


class LiveTranscriber:
    """Turn a live audio source into a stream of PARTIAL / FINAL events.

    ``source`` defaults to the default microphone. Call ``source.close()``
    (e.g. from a signal handler) to stop; pending text is flushed as a final.

    ``refiner`` (a provider name or instance that supports ``transcribe_audio``,
    e.g. ``"whisper"``) re-transcribes each finished utterance and replaces the
    streaming engine's text in the FINAL event. Partials stay instant; finals
    are slower but more accurate (accents, casing, punctuation). If refinement
    fails or finds no speech, the streaming engine's text is kept.

    ``format_output`` applies light casing/period clean-up to single-case engine
    output; pass ``False`` for the raw text.
    """

    def __init__(
        self,
        provider: str | Provider = DEFAULT_LIVE_PROVIDER,
        options: TranscriptionOptions | None = None,
        format_output: bool = True,
        refiner: str | Provider | None = None,
        refine_options: TranscriptionOptions | None = None,
    ) -> None:
        self.provider = get_provider(provider) if isinstance(provider, str) else provider
        self.options = options or TranscriptionOptions()
        self.format_output = format_output
        self.refiner = get_provider(refiner) if isinstance(refiner, str) else refiner
        self.refine_options = refine_options or TranscriptionOptions()

    def _refine(self, event: TranscriptEvent, tee: _AudioTee, seg_start: float) -> TranscriptEvent:
        audio = tee.slice(max(0.0, seg_start - REFINE_LEAD_IN), event.end or 0.0)
        if len(audio) == 0:
            return event
        try:
            text = self.refiner.transcribe_audio(audio, self.refine_options)
        except ProviderError as e:
            log.warning("Refinement failed, keeping streaming text: %s", e)
            return event
        if not text:
            log.info("Refiner heard no speech; keeping streaming text")
            return event
        if not _agrees(event.text, text):
            log.warning("Refined text %r disagrees with %r; keeping streaming text", text, event.text)
            return event
        log.info("Refined %r -> %r", event.text, text)
        return replace(event, text=text)

    def stream(self, source: AudioSource | None = None) -> Iterator[TranscriptEvent]:
        if self.refiner is not None:
            self.refiner.warm_up(self.refine_options)  # fail early, load before the mic opens
        if source is None:
            from ..audio.source import MicSource

            source = MicSource()
        log.info("Live transcription with provider '%s'", self.provider.name)

        tee = _AudioTee(source.chunks())
        seg_start = 0.0  # where the current utterance's audio begins
        try:
            for event in self.provider.transcribe_stream(tee, self.options):
                if event.kind is EventKind.FINAL:
                    if self.refiner is not None:
                        event = self._refine(event, tee, seg_start)
                    seg_start = event.end if event.end is not None else seg_start
                yield format_event(event) if self.format_output else event
        finally:
            source.close()
