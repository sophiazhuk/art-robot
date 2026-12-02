"""Mic -> FFT -> one drawing speed.

Records a few seconds from the microphone, finds the dominant frequency with
an FFT, and maps it to a single speed used for the whole drawing:
low pitch = slower, high pitch = faster.

Usage from a shape module (e.g. square.py):

    from .audio_speed import draw_audio
    draw_audio("square_audio", make_waypoints, "square")
"""
import numpy as np
import sounddevice as sd

from .drawing import draw

RECORD_SECONDS = 3.0
SAMPLE_RATE = 44100
MIN_SPEED = 0.10     # fraction of planned speed at FREQ_LO
MAX_SPEED = 0.40     # fraction of planned speed at FREQ_HI
FREQ_LO = 100.0      # Hz
FREQ_HI = 2000.0     # Hz


def listen_for_speed(log) -> float:
    """Record from the mic and return a speed in [MIN_SPEED, MAX_SPEED]."""
    log.info(f"Listening for {RECORD_SECONDS:.0f}s...")
    audio = sd.rec(int(RECORD_SECONDS * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                   channels=1, dtype="float64")
    sd.wait()
    audio = audio[:, 0]

    mag = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    freqs = np.fft.rfftfreq(len(audio), d=1.0 / SAMPLE_RATE)

    # Only look in the band we care about; ignore rumble and hiss.
    band = (freqs >= FREQ_LO) & (freqs <= FREQ_HI)
    if not band.any() or mag[band].max() < 1e-6:
        log.warn("No sound detected, using minimum speed.")
        return MIN_SPEED

    peak = freqs[band][np.argmax(mag[band])]
    norm = np.log(peak / FREQ_LO) / np.log(FREQ_HI / FREQ_LO)   # 0..1
    speed = MIN_SPEED + norm * (MAX_SPEED - MIN_SPEED)
    log.info(f"Dominant frequency {peak:.0f} Hz -> speed {speed:.2f}")
    return speed


def draw_audio(node_name: str, make_waypoints, label: str):
    """drawing.draw(), with the speed taken from the mic before the arm moves."""
    draw(node_name, make_waypoints, label, speed=listen_for_speed)
