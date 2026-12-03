"""Mic -> FFT -> one drawing speed.

Records a few seconds from the microphone, finds the dominant frequency with
an FFT, and maps it to a single speed used for the whole drawing:
low pitch = slower, high pitch = faster.

Usage from a shape module (e.g. square.py):
    from .audio_speed import draw_audio
    draw_audio("square_audio", make_waypoints, "square")

LED: while it listens and draws, the Arduino LEDs react to the same sound
(led_strip.LightShow). red = bass, yellow = low-mids, green = high-mids,
blue = treble; clear "check" = sound is playing; clear "beat" = flashes on beats.
"""
import numpy as np
import sounddevice as sd

from .drawing import draw
from .audio_analysis import dominant_frequency, pitch_to_n            # shared FFT
from .led_strip import LightShow                                      # LED: effects + Arduino

RECORD_SECONDS = 3.0
SAMPLE_RATE = 44100
MIN_SPEED = 0.10     # fraction of planned speed at FREQ_LO
MAX_SPEED = 0.40     # fraction of planned speed at FREQ_HI
FREQ_LO = 100.0      # Hz
FREQ_HI = 2000.0     # Hz


def record(log, show, seconds):
    """Record `seconds` of sound: from the light show's stream or mic
    Returns (audio, sample_rate)."""
    log.info(f"Listening for {seconds:.0f}s...")
    if show is not None:                                           
        return show.record(seconds), show.sr
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                   channels=1, dtype="float64")
    sd.wait()
    return audio[:, 0], SAMPLE_RATE


def speed_from_audio(audio, sample_rate, log) -> float:
    """Dominant frequency -> one speed in [MIN_SPEED, MAX_SPEED]."""
    peak = dominant_frequency(audio, sample_rate, FREQ_LO, FREQ_HI)
    norm = pitch_to_n(peak, FREQ_LO, FREQ_HI)                         # 0..1
    if norm is None:
        log.warn("No sound detected, using minimum speed.")
        return MIN_SPEED

    speed = MIN_SPEED + norm * (MAX_SPEED - MIN_SPEED)
    log.info(f"Dominant frequency {peak:.0f} Hz -> speed {speed:.2f}")
    return speed


def listen_for_speed(log, show=None) -> float:
    """Record from the mic and return a speed in [MIN_SPEED, MAX_SPEED]."""
    audio, sample_rate = record(log, show, RECORD_SECONDS)
    return speed_from_audio(audio, sample_rate, log)


def draw_audio(node_name: str, make_waypoints, label: str):
    """drawing.draw(), with the speed taken from the mic before the arm moves."""
    show = LightShow()                                                # LED: lights on
    show.start()
    try:
        draw(node_name, make_waypoints, label,
             speed=lambda log: listen_for_speed(log, show))
    finally:
        show.stop()                                                   # LED: lights off
