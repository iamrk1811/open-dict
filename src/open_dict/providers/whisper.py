"""Local Whisper provider (via faster-whisper).

Runs fully on-device. The model is downloaded once on first use and cached;
after that no network access is needed.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from pathlib import Path

from ..core.events import EventKind, TranscriptEvent, TranscriptionOptions
from ..core.provider import Provider
from ..errors import ProviderError

log = logging.getLogger(__name__)

DEFAULT_MODEL = "base"
NO_SPEECH_MAX = 0.6
LOGPROB_MIN = -1.0


class WhisperProvider(Provider):
    name = "whisper"

    def __init__(self) -> None:
        self._models: dict[str, object] = {}

    def _load(self, model_name: str):
        if model_name in self._models:
            return self._models[model_name]
        try:
            from faster_whisper import WhisperModel
        except ImportError as e:
            raise ProviderError(
                "The 'whisper' provider needs faster-whisper. "
                "Install it with: pip install 'open-dict[whisper]'"
            ) from e
        log.info("Loading Whisper model '%s'", model_name)
        try:
            model = WhisperModel(model_name, device="auto", compute_type="auto")
        except Exception as e:  # engine raises many types
            raise ProviderError(f"Failed to load Whisper model '{model_name}': {e}") from e
        self._models[model_name] = model
        return model

    def warm_up(self, options: TranscriptionOptions) -> None:
        self._load(options.model or DEFAULT_MODEL)

    def transcribe_audio(self, audio, options: TranscriptionOptions) -> str:
        model = self._load(options.model or DEFAULT_MODEL)
        try:
            segments, _ = model.transcribe(
                audio,
                language=options.language,
                beam_size=5,
                vad_filter=True,  # ignore the leading/trailing silence around a dictated phrase
                condition_on_previous_text=False,
                **options.extra,
            )
            # Drop segments Whisper itself doubts: likely non-speech with low confidence.
            kept = [
                seg.text.strip()
                for seg in segments
                if not (seg.no_speech_prob > NO_SPEECH_MAX and seg.avg_logprob < LOGPROB_MIN)
            ]
            return " ".join(t for t in kept if t).strip()
        except Exception as e:
            raise ProviderError(f"Whisper failed on live audio: {e}") from e

    def transcribe_file(
        self, path: Path, options: TranscriptionOptions
    ) -> Iterator[TranscriptEvent]:
        model = self._load(options.model or DEFAULT_MODEL)
        try:
            segments, info = model.transcribe(
                str(path), language=options.language, **options.extra
            )
            log.info("Detected language: %s", info.language)
            for seg in segments:
                text = seg.text.strip()
                if text:
                    yield TranscriptEvent(EventKind.FINAL, text, seg.start, seg.end)
        except ProviderError:
            raise
        except Exception as e:
            raise ProviderError(f"Whisper failed on {path}: {e}") from e
