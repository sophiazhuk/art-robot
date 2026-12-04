"""Audio -> pitch. Pure numpy, no ROS, no audio hardware.

Shared by the spiral preview (test_spiral.py) and the live sources
(audio_sources.py), so both agree on what a note means. audio_speed.py
keeps its own older 100-2000 Hz band.
"""
import numpy as np

FREQ_LO = 200.0            # Hz; ignore rumble below (200-1000 chosen from the Mozart clip)
FREQ_HI = 1000.0           # Hz; ignore hiss and overtones above
SILENCE_RMS = 0.01         # fraction of full scale; quieter than this = silence


def dominant_frequency(samples: np.ndarray, rate: int, lo: float = FREQ_LO, hi: float = FREQ_HI,
                       silence: float = SILENCE_RMS) -> float | None:
    """Strongest frequency in lo..hi Hz, or None if quieter than `silence` (RMS, 0..1)."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.size < 2 or np.sqrt(np.mean(samples ** 2)) < silence:
        return None
    mag = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / rate)
    band = (freqs >= lo) & (freqs <= hi)
    if not band.any() or mag[band].max() < 1e-6:
        return None
    return float(freqs[band][np.argmax(mag[band])])


def pitch_to_n(freq: float | None, lo: float = FREQ_LO, hi: float = FREQ_HI) -> float | None:
    """Map a frequency to 0..1 on a log scale (lo -> 0, hi -> 1), clamped."""
    if freq is None:
        return None
    n = np.log(freq / lo) / np.log(hi / lo)
    return float(min(1.0, max(0.0, n)))
