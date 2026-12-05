"""The interface every speech recognition engine implements."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from ..errors import ProviderError
from .events import TranscriptEvent, TranscriptionOptions

if TYPE_CHECKING:
    import numpy as np


class Provider:
    """A local speech recognition engine.

    Providers must run on-device: no audio may be sent over the network.

    A provider implements ``transcribe_file`` (recorded audio),
    ``transcribe_stream`` (live audio), or both. Unsupported modes raise
    ``ProviderError`` by default.
    """

    name: str

    def transcribe_file(
        self, path: Path, options: TranscriptionOptions
    ) -> Iterator[TranscriptEvent]:
        """Yield events for the audio file at ``path``."""
        raise ProviderError(f"Provider '{self.name}' does not support file transcription")

    def transcribe_stream(
        self, chunks: Iterable[np.ndarray], options: TranscriptionOptions
    ) -> Iterator[TranscriptEvent]:
        """Yield ``PARTIAL`` and ``FINAL`` events for live audio.

        ``chunks`` are mono float32 arrays at 16 kHz in the range [-1, 1].
        When ``chunks`` is exhausted the provider must flush any pending
        text as a final event.
        """
        raise ProviderError(f"Provider '{self.name}' does not support live transcription")

    def transcribe_audio(self, audio: np.ndarray, options: TranscriptionOptions) -> str:
        """Transcribe one in-memory utterance (mono float32, 16 kHz) to text.

        Used to refine the text of utterances finalised by a streaming engine.
        """
        raise ProviderError(f"Provider '{self.name}' cannot transcribe in-memory audio")

    def warm_up(self, options: TranscriptionOptions) -> None:
        """Optionally load models ahead of time so the first request isn't slow."""
