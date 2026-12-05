import io
import tarfile
import wave
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from open_dict import EventKind, LiveTranscriber, Provider, ProviderError, TranscriptEvent
from open_dict.audio.source import SAMPLE_RATE, WavSource
from open_dict.providers import models
from open_dict.cli.main import main


def write_wav(path: Path, seconds: float, rate: int = SAMPLE_RATE, channels: int = 1) -> Path:
    n = int(seconds * rate)
    tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(n) / rate) * 32767).astype("<i2")
    data = np.repeat(tone, channels) if channels > 1 else tone
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(data.tobytes())
    return path


class CountingProvider(Provider):
    """Emits a partial per chunk and a final at the end."""

    name = "counting"

    def transcribe_stream(self, chunks, options):
        total = 0
        for chunk in chunks:
            total += len(chunk)
            yield TranscriptEvent(EventKind.PARTIAL, f"{total} samples")
        yield TranscriptEvent(EventKind.FINAL, f"{total} samples")


def test_wav_source_chunks_and_format(tmp_path):
    wav = write_wav(tmp_path / "a.wav", 1.0)
    chunks = list(WavSource(wav, block_ms=100).chunks())
    assert len(chunks) == 10
    assert all(c.dtype == np.float32 and c.ndim == 1 for c in chunks)
    assert sum(len(c) for c in chunks) == SAMPLE_RATE


def test_wav_source_resamples_and_downmixes(tmp_path):
    wav = write_wav(tmp_path / "a.wav", 1.0, rate=48000, channels=2)
    total = sum(len(c) for c in WavSource(wav).chunks())
    assert abs(total - SAMPLE_RATE) <= 10


def test_wav_source_stops_on_close(tmp_path):
    src = WavSource(write_wav(tmp_path / "a.wav", 1.0))
    it = src.chunks()
    next(it)
    src.close()
    assert list(it) == []


def test_live_transcriber_streams_events(tmp_path):
    wav = write_wav(tmp_path / "a.wav", 0.5)
    events = list(LiveTranscriber(CountingProvider(), format_output=False).stream(WavSource(wav)))
    assert [e.kind for e in events].count(EventKind.PARTIAL) == 5
    assert events[-1].kind is EventKind.FINAL
    assert events[-1].text == f"{SAMPLE_RATE // 2} samples"


def test_provider_without_live_support(tmp_path):
    class FileOnly(Provider):
        name = "fileonly"

    wav = write_wav(tmp_path / "a.wav", 0.2)
    with pytest.raises(ProviderError):
        list(LiveTranscriber(FileOnly()).stream(WavSource(wav)))


def test_missing_model_gives_download_hint(tmp_path, monkeypatch, capsys):
    pytest.importorskip("sherpa_onnx")
    monkeypatch.setenv("OPEN_DICT_MODELS", str(tmp_path / "empty"))
    wav = write_wav(tmp_path / "a.wav", 0.2)
    assert main(["live", "--from-file", str(wav)]) == 1
    assert "models download" in capsys.readouterr().err


def test_resolve_model(tmp_path, monkeypatch):
    monkeypatch.setenv("OPEN_DICT_MODELS", str(tmp_path))
    assert models.resolve_model("zipformer-en") is None
    (tmp_path / models.MODELS["zipformer-en"].dirname).mkdir()
    assert models.resolve_model("zipformer-en") is not None
    assert models.resolve_model(str(tmp_path)) == tmp_path


def test_safe_extract_blocks_path_traversal(tmp_path):
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w") as tf:
        info = tarfile.TarInfo("../evil.txt")
        info.size = 1
        tf.addfile(info, io.BytesIO(b"x"))
    buf.seek(0)
    with tarfile.open(fileobj=buf) as tf, pytest.raises(ProviderError):
        models._safe_extract(tf, tmp_path / "dest")
    assert not (tmp_path / "evil.txt").exists()


def test_models_list_cli(capsys, tmp_path, monkeypatch):
    monkeypatch.setenv("OPEN_DICT_MODELS", str(tmp_path))
    assert main(["models", "list"]) == 0
    assert "zipformer-en" in capsys.readouterr().out


def test_live_transcriber_formats_by_default_and_raw_opt_out(tmp_path):
    class Shouty(Provider):
        name = "shouty"

        def transcribe_stream(self, chunks, options):
            list(chunks)
            yield TranscriptEvent(EventKind.FINAL, "HELLO THERE")

    wav = write_wav(tmp_path / "a.wav", 0.2)
    assert list(LiveTranscriber(Shouty()).stream(WavSource(wav)))[0].text == "Hello there."
    raw = list(LiveTranscriber(Shouty(), format_output=False).stream(WavSource(wav)))
    assert raw[0].text == "HELLO THERE"


def test_sherpa_refeeds_preroll_after_endpoint(tmp_path):
    from open_dict import TranscriptionOptions
    from open_dict.providers.sherpa import SherpaProvider

    class Stream:
        def __init__(self):
            self.fed = []  # (call index, samples)

        def accept_waveform(self, rate, samples):
            self.fed.append(len(samples))

        def input_finished(self):
            pass

    class Rec:
        def __init__(self):
            self.stream = Stream()
            self.chunks_seen = 0
            self.resets_at = []

        def create_stream(self):
            return self.stream

        def is_ready(self, s):
            return False

        def decode_stream(self, s):
            pass

        def get_result(self, s):
            return "hello"

        def is_endpoint(self, s):
            self.chunks_seen += 1
            return self.chunks_seen == 5

        def reset(self, s):
            self.resets_at.append(len(s.fed))

    rec = Rec()
    provider = SherpaProvider()
    provider._recognizers["m"] = rec
    wav = write_wav(tmp_path / "a.wav", 1.0)  # ten 100 ms chunks
    list(provider.transcribe_stream(WavSource(wav).chunks(), TranscriptionOptions(model="m")))

    assert rec.resets_at == [5]  # 5 chunks fed before the reset
    refed = rec.stream.fed[5:8]  # chunks re-fed right after it: 300 ms = 3 x 1600
    assert refed == [1600, 1600, 1600]


class TwoUtterances(Provider):
    """Streaming stub: finals at 0.5 s and 1.0 s (end of audio), 0.5 s each."""

    name = "two"

    def transcribe_stream(self, chunks, options):
        total = 0
        for chunk in chunks:
            total += len(chunk)
            if total == SAMPLE_RATE // 2:
                yield TranscriptEvent(EventKind.FINAL, "FIRST ONE", 0.2, 0.5)
        yield TranscriptEvent(EventKind.FINAL, "SECOND ONE", 0.7, total / SAMPLE_RATE)


class RecordingRefiner(Provider):
    name = "rec"

    def __init__(self, reply=lambda n: f"Refined {n}", error=False):
        self.audio_lengths = []
        self.reply = reply
        self.error = error
        self.warmed = False

    def warm_up(self, options):
        self.warmed = True

    def transcribe_audio(self, audio, options):
        if self.error:
            raise ProviderError("boom")
        self.audio_lengths.append(len(audio))
        return self.reply(len(self.audio_lengths))


def _run(tmp_path, refiner):
    wav = write_wav(tmp_path / "a.wav", 1.0)
    lt = LiveTranscriber(TwoUtterances(), refiner=refiner)
    return list(lt.stream(WavSource(wav)))


def test_refiner_replaces_final_text_with_correct_audio_slices(tmp_path):
    refiner = RecordingRefiner(reply=lambda n: ["First one, really.", "Second one!"][n - 1])
    events = _run(tmp_path, refiner)
    assert refiner.warmed
    assert [e.text for e in events] == ["First one, really.", "Second one!"]
    # utterance 1: [0, 0.5] (lead-in clamps at 0); utterance 2: [0.5 - 0.3, 1.0]
    assert refiner.audio_lengths == [8000, 12800]
    assert events[0].start == 0.2 and events[0].end == 0.5  # timing preserved


def test_refiner_failure_keeps_streaming_text(tmp_path):
    events = _run(tmp_path, RecordingRefiner(error=True))
    assert [e.text for e in events] == ["First one.", "Second one."]


def test_refiner_empty_result_keeps_streaming_text(tmp_path):
    events = _run(tmp_path, RecordingRefiner(reply=lambda n: ""))
    assert [e.text for e in events] == ["First one.", "Second one."]


def test_no_refiner_leaves_text_alone(tmp_path):
    assert [e.text for e in _run(tmp_path, None)] == ["First one.", "Second one."]


def test_refiner_hallucination_is_rejected(tmp_path):
    refiner = RecordingRefiner(reply=lambda n: "Thank you so much for watching. Have a great day.")
    events = _run(tmp_path, refiner)
    assert [e.text for e in events] == ["First one.", "Second one."]


def test_refiner_accent_correction_is_accepted(tmp_path):
    from open_dict.core.live import _agrees

    assert _agrees("HELLO THIS IS A TEST OF OPEN DICT", "Hello, this is a test of OpenDict.")
    assert _agrees("I WENT TO THE MARKIT", "I went to the market.")
    assert not _agrees("THE", "Thank you so much for watching.")
