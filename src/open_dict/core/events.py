"""Event and result types.

Transcription is modelled as a stream of events so that file transcription
(Phase 1) and live dictation (Phase 2) share one pipeline. File transcription
only ever emits ``FINAL`` events; live dictation will also emit ``PARTIAL``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class EventKind(str, Enum):
    PARTIAL = "partial"  # provisional text, may be revised
    FINAL = "final"  # committed text for a finished utterance


@dataclass(frozen=True)
class TranscriptEvent:
    kind: EventKind
    text: str
    start: float | None = None  # seconds from start of audio, if known
    end: float | None = None


@dataclass(frozen=True)
class TranscriptionOptions:
    """Provider-agnostic options. Providers ignore what they don't support."""

    language: str | None = None  # e.g. "en"; None = auto-detect
    model: str | None = None  # provider-specific model name or path
    extra: dict = field(default_factory=dict)  # provider-specific passthrough


@dataclass(frozen=True)
class Transcription:
    text: str
    events: tuple[TranscriptEvent, ...]
    language: str | None = None
