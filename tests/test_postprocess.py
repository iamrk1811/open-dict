import pytest

from open_dict import EventKind, TranscriptEvent
from open_dict.core.postprocess import format_event, format_text


@pytest.mark.parametrize(
    "raw,final,expected",
    [
        ("HELLO WORLD", True, "Hello world."),
        ("HELLO WORLD", False, "Hello world"),
        ("i think i'm done and i'll go", True, "I think I'm done and I'll go."),
        ("WHAT IS THIS?", True, "What is this?"),
        ("Already Formatted, Thanks", True, "Already Formatted, Thanks"),
        ("   ", True, ""),
        ("A TEST OF OPEN DICT", True, "A test of open dict."),
    ],
)
def test_format_text(raw, final, expected):
    assert format_text(raw, final=final) == expected


def test_does_not_touch_i_inside_words():
    assert format_text("this is it", final=True) == "This is it."


def test_format_event_keeps_timing():
    e = TranscriptEvent(EventKind.FINAL, "HI THERE", 1.0, 2.0)
    out = format_event(e)
    assert (out.text, out.start, out.end, out.kind) == ("Hi there.", 1.0, 2.0, EventKind.FINAL)
