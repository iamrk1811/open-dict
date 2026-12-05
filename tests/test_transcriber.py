from pathlib import Path

import pytest

from open_dict import (
    AudioError,
    EventKind,
    Provider,
    ProviderNotFoundError,
    Transcriber,
    TranscriptEvent,
    TranscriptionOptions,
)
from open_dict.cli.main import main


class FakeProvider(Provider):
    name = "fake"

    def transcribe_file(self, path, options):
        yield TranscriptEvent(EventKind.FINAL, "hello", 0.0, 1.0)
        yield TranscriptEvent(EventKind.FINAL, "world", 1.0, 2.0)


@pytest.fixture
def wav(tmp_path: Path) -> Path:
    p = tmp_path / "a.wav"
    p.write_bytes(b"RIFF")
    return p


def test_transcribe_joins_events(wav):
    result = Transcriber(FakeProvider()).transcribe_file(wav)
    assert result.text == "hello world"
    assert len(result.events) == 2


def test_stream_yields_events(wav):
    events = list(Transcriber(FakeProvider()).stream_file(wav))
    assert [e.text for e in events] == ["hello", "world"]


def test_missing_file():
    with pytest.raises(AudioError):
        Transcriber(FakeProvider()).transcribe_file("/nope/missing.wav")


def test_unsupported_extension(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("x")
    with pytest.raises(AudioError):
        Transcriber(FakeProvider()).transcribe_file(p)


def test_unknown_provider():
    with pytest.raises(ProviderNotFoundError):
        Transcriber("nope")


def test_options_default():
    assert Transcriber(FakeProvider()).options == TranscriptionOptions()


def test_cli_reports_error(capsys):
    assert main(["transcribe", "/nope/missing.wav"]) == 1
    assert "error:" in capsys.readouterr().err
