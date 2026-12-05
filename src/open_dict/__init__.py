"""open-dict: lightweight, reusable, fully local speech-to-text."""

from .core.events import EventKind, TranscriptEvent, Transcription, TranscriptionOptions
from .core.live import LiveTranscriber
from .core.provider import Provider
from .core.transcriber import Transcriber
from .errors import AudioError, OpenDictError, ProviderError, ProviderNotFoundError
from .providers.registry import register_provider

__all__ = [
    "AudioError",
    "EventKind",
    "LiveTranscriber",
    "OpenDictError",
    "Provider",
    "ProviderError",
    "ProviderNotFoundError",
    "Transcriber",
    "TranscriptEvent",
    "Transcription",
    "TranscriptionOptions",
    "register_provider",
]
__version__ = "0.1.0"
