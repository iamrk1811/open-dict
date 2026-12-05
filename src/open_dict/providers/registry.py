"""Provider registry. Providers are created lazily so optional dependencies
are only imported when a provider is actually used."""

from __future__ import annotations

from collections.abc import Callable

from ..core.provider import Provider
from ..errors import ProviderNotFoundError

_FACTORIES: dict[str, Callable[[], Provider]] = {}


def register_provider(name: str, factory: Callable[[], Provider]) -> None:
    _FACTORIES[name] = factory


def get_provider(name: str) -> Provider:
    try:
        factory = _FACTORIES[name]
    except KeyError:
        available = ", ".join(sorted(_FACTORIES)) or "none"
        raise ProviderNotFoundError(
            f"Unknown provider '{name}'. Available: {available}"
        ) from None
    return factory()


def available_providers() -> list[str]:
    return sorted(_FACTORIES)


def _whisper() -> Provider:
    from .whisper import WhisperProvider

    return WhisperProvider()


register_provider("whisper", _whisper)


def _sherpa() -> Provider:
    from .sherpa import SherpaProvider

    return SherpaProvider()


register_provider("sherpa", _sherpa)
