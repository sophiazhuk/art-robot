"""Audio -> pitch. Pure numpy, no ROS, no audio hardware.

Same band and log mapping as audio_speed.py, so the live listener, the
spiral preview and the speed mapping all agree on what a note means.
"""
import numpy as np

FREQ_LO = 100.0            # Hz; ignore rumble below
FREQ_HI = 2000.0           # Hz; ignore hiss above
SILENCE_RMS = 0.01         # fraction of full scale; quieter than this = silence


def dominant_frequency(samples: np.ndarray, rate: int,
                       lo: float = FREQ_LO, hi: float = FREQ_HI) -> float | None:
    """Strongest frequency in lo..hi Hz, or None if the clip is silent."""
    samples = np.asarray(samples, dtype=np.float64)
    if samples.size < 2 or np.sqrt(np.mean(samples ** 2)) < SILENCE_RMS:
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
