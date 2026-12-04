"""Pitch sources for the live spiral. No ROS.

Every source has the same interface, so the live loop doesn't care where
the sound comes from:

    src.start()                  start the clock (the loop calls this as the pen goes down)
    src.reading() -> float|None  dominant frequency of the last `window` seconds; None = silence
    src.finished() -> bool       True once the audio has run out (a mic never finishes)
    src.level                    loudness (RMS, 0..1) of the last reading, for the logs
    src.close()                  release the audio device

Pick one with make_source("mic" | "clip.wav" | "sweep").

Check a source without the robot (prints readings for 10 s):
    pixi run mic-test                        # microphone
    AUDIO=mozart.wav pixi run mic-test       # or a file / sweep
"""
import os
import sys
import threading
import time
import wave

import numpy as np

from .audio_analysis import FREQ_HI, FREQ_LO, SILENCE_RMS, dominant_frequency, pitch_to_n

WINDOW = 0.5               # seconds of audio analysed per reading
MIC_BLOCK = 1024           # samples per callback from the sound card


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
        self.level = 0.0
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
            self.level = 0.0
            return None
        x = self.data[start:end]
        self.level = float(np.sqrt(np.mean(x ** 2)))
        return dominant_frequency(x, self.rate)

    def finished(self) -> bool:
        return self.elapsed() >= self.length

    def close(self):
        pass


class SweepSource:
    """Made-up tone gliding from FREQ_LO to FREQ_HI over `seconds`. No file, no hardware."""

    def __init__(self, seconds: float = 25.0):
        self.seconds = seconds
        self.name = f"sweep {FREQ_LO:g}-{FREQ_HI:g} Hz over {seconds:g} s"
        self.level = 0.5
        self.t0 = None

    def start(self):
        self.t0 = time.monotonic()

    def elapsed(self) -> float:
        return 0.0 if self.t0 is None else time.monotonic() - self.t0

    def reading(self) -> float | None:
        return FREQ_LO * (FREQ_HI / FREQ_LO) ** min(1.0, self.elapsed() / self.seconds)

    def finished(self) -> bool:
        return self.elapsed() >= self.seconds

    def close(self):
        pass


class MicSource:
    """Live microphone, kept in a rolling `window`-second buffer by a background callback.

    MIC picks the device: its index or part of its name (list them with
    `pixi run python -m sounddevice`); unset = system default. The stream opens
    at the mic's own sample rate (many USB mics only do 48000) and starts here,
    so a missing mic fails before the arm moves. MIC_SILENCE (RMS, default 0.01)
    sets how quiet counts as silence: lower it if a far-away mic reads silent.
    """

    def __init__(self, window: float = WINDOW):
        import sounddevice as sd                        # only needed for the mic
        dev = os.environ.get("MIC", "").strip()
        dev = int(dev) if dev.isdigit() else (dev or None)
        self.silence = float(os.environ.get("MIC_SILENCE", SILENCE_RMS))
        try:
            self.rate = int(sd.query_devices(dev, "input")["default_samplerate"])
            self.stream = sd.InputStream(device=dev, samplerate=self.rate, channels=1, dtype="float32",
                                         blocksize=MIC_BLOCK, callback=self._callback)
        except Exception as e:
            raise OSError(f"No usable microphone (MIC={dev or 'default'}): {e}. "
                          "List devices with: pixi run python -m sounddevice") from e
        self.window = window
        self.buf = np.zeros(int(window * self.rate))
        self.lock = threading.Lock()
        self.level = 0.0
        self.name = f"microphone {dev if dev is not None else '(default)'} at {self.rate} Hz"
        self.t0 = None
        self.stream.start()

    def _callback(self, indata, frames, time_info, status):   # runs on the audio thread
        x = indata[:, 0].astype(np.float64)
        with self.lock:
            if len(x) >= len(self.buf):
                self.buf[:] = x[-len(self.buf):]
            else:
                self.buf = np.roll(self.buf, -len(x))
                self.buf[-len(x):] = x

    def start(self):
        self.t0 = time.monotonic()

    def reading(self) -> float | None:
        with self.lock:
            x = self.buf.copy()
        self.level = float(np.sqrt(np.mean(x ** 2)))
        return dominant_frequency(x, self.rate, silence=self.silence)

    def finished(self) -> bool:
        return False                                    # stops on time limit, full spiral or Ctrl+C

    def close(self):
        self.stream.stop()
        self.stream.close()


def make_source(spec: str):
    """'mic', a path ending in .wav, or 'sweep'."""
    if spec == "mic":
        return MicSource()
    if spec == "sweep":
        return SweepSource()
    if spec.lower().endswith(".wav"):
        return WavSource(spec)
    raise ValueError(f"Unknown AUDIO source {spec!r}: use 'mic', a .wav path or 'sweep'.")


def main():
    """Print a reading every 0.5 s for 10 s: check a mic (or file) before using the arm."""
    spec = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("AUDIO", "mic")
    seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
    try:
        src = make_source(spec)
    except (OSError, ValueError) as e:
        sys.exit(f"AUDIO={spec}: {e}")
    print(f"Listening to {src.name} for {seconds:g} s (band {FREQ_LO:g}-{FREQ_HI:g} Hz). "
          "Play some music near the mic.")
    src.start()
    t_end = time.monotonic() + seconds
    try:
        while time.monotonic() < t_end and not src.finished():
            time.sleep(0.5)
            f = src.reading()
            n = pitch_to_n(f)
            bar = "#" * int(round(20 * n)) if n is not None else ""
            print(f"level {src.level:.3f}  " + ("silence" if f is None else f"{f:6.0f} Hz  n={n:.2f}  {bar}"))
    finally:
        src.close()


if __name__ == "__main__":
    main()
