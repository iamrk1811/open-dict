"""Public entry point for transcription."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

from ..audio.loader import validate_audio_file
from ..providers.registry import get_provider
from .events import TranscriptEvent, Transcription, TranscriptionOptions
from .provider import Provider

log = logging.getLogger(__name__)

DEFAULT_PROVIDER = "whisper"


class Transcriber:
    """Transcribe audio with a local provider.

    ``provider`` may be a registered provider name or a ``Provider`` instance.
    """

    def __init__(
        self,
        provider: str | Provider = DEFAULT_PROVIDER,
        options: TranscriptionOptions | None = None,
    ) -> None:
        self.provider = get_provider(provider) if isinstance(provider, str) else provider
        self.options = options or TranscriptionOptions()

    def stream_file(self, path: str | Path) -> Iterator[TranscriptEvent]:
        """Yield events as they are produced."""
        audio = validate_audio_file(path)
        log.info("Transcribing %s with provider '%s'", audio, self.provider.name)
        yield from self.provider.transcribe_file(audio, self.options)

    def transcribe_file(self, path: str | Path) -> Transcription:
        """Transcribe a whole file and return the full result."""
        events = tuple(self.stream_file(path))
        text = " ".join(e.text for e in events)
        return Transcription(text=text, events=events, language=self.options.language)
