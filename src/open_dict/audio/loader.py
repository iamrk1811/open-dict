"""Audio file validation.

Decoding is delegated to the provider's engine for now; this layer only makes
sure the input is something we can reasonably hand over.
"""

from __future__ import annotations

from pathlib import Path

from ..errors import AudioError

SUPPORTED_EXTENSIONS = frozenset(
    {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".opus", ".aac", ".webm", ".mp4"}
)


def validate_audio_file(path: str | Path) -> Path:
    p = Path(path).expanduser()
    if not p.exists():
        raise AudioError(f"Audio file not found: {p}")
    if not p.is_file():
        raise AudioError(f"Not a file: {p}")
    if p.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise AudioError(
            f"Unsupported audio format '{p.suffix}'. "
            f"Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )
    return p
