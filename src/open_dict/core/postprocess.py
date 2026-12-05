"""Light, offline text clean-up for engines that emit unpunctuated, single-case text.

This is deliberately simple (no punctuation model): sentence casing, a
capitalised pronoun "I", and a closing period on finished utterances. Text
that already has mixed case is assumed to be formatted by the engine and is
returned untouched.
"""

from __future__ import annotations

import re
from dataclasses import replace

from .events import EventKind, TranscriptEvent

_PRONOUN_I = re.compile(r"\bi(?=\b|'(?:m|ll|ve|d)\b)")
_TERMINAL = ".?!"


def format_text(text: str, final: bool = False) -> str:
    text = text.strip()
    if not text or not (text.isupper() or text.islower()):
        return text
    text = text.lower()
    text = _PRONOUN_I.sub("I", text)
    text = text[0].upper() + text[1:]
    if final and text[-1] not in _TERMINAL:
        text += "."
    return text


def format_event(event: TranscriptEvent) -> TranscriptEvent:
    return replace(event, text=format_text(event.text, final=event.kind is EventKind.FINAL))
