"""Exception types raised by open-dict."""


class OpenDictError(Exception):
    """Base class for all open-dict errors."""


class AudioError(OpenDictError):
    """The audio input is missing, unreadable or unsupported."""


class ProviderError(OpenDictError):
    """A speech recognition provider failed or is unavailable."""


class ProviderNotFoundError(ProviderError):
    """No provider is registered under the requested name."""
