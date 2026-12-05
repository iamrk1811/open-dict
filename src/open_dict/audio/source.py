"""Audio sources for live transcription.

Every source yields mono float32 chunks at 16 kHz in [-1, 1]. Requires numpy
(and sounddevice for the microphone): ``pip install 'open-dict[live]'``.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import wave
from abc import ABC, abstractmethod
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from ..errors import AudioError

log = logging.getLogger(__name__)

SAMPLE_RATE = 16000


class AudioSource(ABC):
    @abstractmethod
    def chunks(self) -> Iterator[np.ndarray]:
        """Yield audio chunks until the source ends or ``close()`` is called."""

    @abstractmethod
    def close(self) -> None:
        """Ask the source to stop. Safe to call from a signal handler or thread."""


class MicSource(AudioSource):
    """Live microphone input via PortAudio (sounddevice)."""

    def __init__(self, device: int | str | None = None, block_ms: int = 100) -> None:
        self.device = device
        self.block_size = SAMPLE_RATE * block_ms // 1000
        self._stop = threading.Event()

    def chunks(self) -> Iterator[np.ndarray]:
        try:
            import sounddevice as sd
        except (ImportError, OSError) as e:
            raise AudioError(
                "Microphone input needs sounddevice. "
                "Install it with: pip install 'open-dict[live]'"
            ) from e

        q: queue.Queue[np.ndarray] = queue.Queue()

        def callback(indata, frames, time_info, status) -> None:
            if status:
                log.warning("Audio input status: %s", status)
            q.put(indata[:, 0].copy())

        try:
            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                blocksize=self.block_size,
                device=self.device,
                callback=callback,
            )
            stream.start()
        except Exception as e:
            raise AudioError(f"Could not open the microphone: {e}") from e

        try:
            while not self._stop.is_set():
                try:
                    yield q.get(timeout=0.2)
                except queue.Empty:
                    continue
        finally:
            stream.stop()
            stream.close()

    def close(self) -> None:
        self._stop.set()


def list_input_devices() -> list[tuple[int, str]]:
    try:
        import sounddevice as sd
    except (ImportError, OSError) as e:
        raise AudioError("Listing devices needs sounddevice: pip install 'open-dict[live]'") from e
    return [
        (i, d["name"]) for i, d in enumerate(sd.query_devices()) if d["max_input_channels"] > 0
    ]


class WavSource(AudioSource):
    """Feeds a 16-bit PCM WAV file as if it were live. Useful for tests and demos."""

    def __init__(self, path: str | Path, block_ms: int = 100, realtime: bool = False) -> None:
        self.path = Path(path)
        self.block_ms = block_ms
        self.realtime = realtime
        self._stop = threading.Event()

    def chunks(self) -> Iterator[np.ndarray]:
        try:
            wf = wave.open(str(self.path), "rb")
        except (OSError, wave.Error, EOFError) as e:
            raise AudioError(f"Cannot read WAV file {self.path}: {e}") from e
        with wf:
            if wf.getsampwidth() != 2:
                raise AudioError("Only 16-bit PCM WAV files are supported for live simulation")
            rate, channels = wf.getframerate(), wf.getnchannels()
            frames_per_block = rate * self.block_ms // 1000
            while not self._stop.is_set():
                raw = wf.readframes(frames_per_block)
                if not raw:
                    return
                audio = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                if channels > 1:
                    audio = audio.reshape(-1, channels).mean(axis=1)
                if rate != SAMPLE_RATE:
                    n = max(1, round(len(audio) * SAMPLE_RATE / rate))
                    audio = np.interp(
                        np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio
                    ).astype(np.float32)
                yield audio
                if self.realtime:
                    time.sleep(self.block_ms / 1000)

    def close(self) -> None:
        self._stop.set()
