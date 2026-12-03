"""Pitch sources for the live spiral. No ROS.

Every source has the same interface, so the live loop doesn't care where
the sound comes from:

    src.start()                  start the clock (the loop calls this as the pen goes down)
    src.reading() -> float|None  dominant frequency of the last `window` seconds; None = silence
    src.finished() -> bool       True once the audio has run out (a mic never finishes)

Pick one with make_source("clip.wav" | "sweep" | "mic"). MicSource is M2.
"""
import time
import wave

import numpy as np

from .audio_analysis import FREQ_HI, FREQ_LO, dominant_frequency

WINDOW = 0.5               # seconds of audio analysed per reading


def read_wav(path: str) -> tuple[np.ndarray, int]:
    """Load a PCM .wav as mono floats in -1..1. Returns (samples, sample_rate)."""
    with wave.open(path, "rb") as w:
        rate, ch, width, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(frames)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
    if dtype is None:
        raise ValueError(f"{path}: {8 * width}-bit samples not supported; export as 16-bit PCM .wav")
    data = np.frombuffer(raw, dtype=dtype).astype(np.float64)
    if width == 1:
        data = (data - 128.0) / 128.0
    else:
        data /= float(np.iinfo(dtype).max)
    return data.reshape(-1, ch).mean(axis=1), rate


class WavSource:
    """Plays a .wav silently in real time: reading() analyses what would be sounding now."""

    def __init__(self, path: str, window: float = WINDOW):
        self.data, self.rate = read_wav(path)
        self.length = len(self.data) / self.rate
        self.window = window
        self.name = path
        self.t0 = None

    def start(self):
        self.t0 = time.monotonic()

    def elapsed(self) -> float:
        return 0.0 if self.t0 is None else time.monotonic() - self.t0

    def reading(self) -> float | None:
        t = min(self.elapsed(), self.length)
        end = int(t * self.rate)
        start = max(0, end - int(self.window * self.rate))
        if end - start < 0.05 * self.rate:
            return None
        return dominant_frequency(self.data[start:end], self.rate)

    def finished(self) -> bool:
        return self.elapsed() >= self.length


class SweepSource:
    """Made-up tone gliding from FREQ_LO to FREQ_HI over `seconds`. No file, no hardware."""

    def __init__(self, seconds: float = 25.0):
        self.seconds = seconds
        self.name = f"sweep {FREQ_LO:g}-{FREQ_HI:g} Hz over {seconds:g} s"
        self.t0 = None

    def start(self):
        self.t0 = time.monotonic()

    def elapsed(self) -> float:
        return 0.0 if self.t0 is None else time.monotonic() - self.t0

    def reading(self) -> float | None:
        return FREQ_LO * (FREQ_HI / FREQ_LO) ** min(1.0, self.elapsed() / self.seconds)

    def finished(self) -> bool:
        return self.elapsed() >= self.seconds


def make_source(spec: str):
    """'sweep', a path ending in .wav, or 'mic'."""
    if spec == "sweep":
        return SweepSource()
    if spec.lower().endswith(".wav"):
        return WavSource(spec)
    if spec == "mic":
        raise NotImplementedError(
            "Mic source is M2 (not written yet). Use AUDIO=clip.wav or AUDIO=sweep for now.")
    raise ValueError(f"Unknown AUDIO source {spec!r}: use a .wav path, 'sweep' or 'mic'.")
