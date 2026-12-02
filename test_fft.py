"""Standalone test of the FFT speed mapping. No ROS needed.

Run:  pixi run python test_fft.py

Part 1 checks the math on synthetic tones (no hardware).
Part 2 plays tones through your speakers and records them with your mic.
"""
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 44100
SECONDS = 2.0
MIN_SPEED, MAX_SPEED = 0.10, 0.40
FREQ_LO, FREQ_HI = 100.0, 2000.0


def freq_to_speed(audio):
    """Same logic as listen_for_speed() in audio_speed.py."""
    mag = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    freqs = np.fft.rfftfreq(len(audio), d=1.0 / SAMPLE_RATE)
    band = (freqs >= FREQ_LO) & (freqs <= FREQ_HI)
    if not band.any() or mag[band].max() < 1e-6:
        return None, MIN_SPEED
    peak = freqs[band][np.argmax(mag[band])]
    norm = np.log(peak / FREQ_LO) / np.log(FREQ_HI / FREQ_LO)
    return peak, MIN_SPEED + norm * (MAX_SPEED - MIN_SPEED)


def tone(freq):
    t = np.arange(int(SECONDS * SAMPLE_RATE)) / SAMPLE_RATE
    return 0.5 * np.sin(2 * np.pi * freq * t)


print("Part 1: synthetic tones (no mic)")
for f in (200, 800, 1800):
    peak, speed = freq_to_speed(tone(f))
    print(f"  {f} Hz in -> detected {peak:.0f} Hz, speed {speed:.2f}")

print("\nPart 2: speakers -> mic (turn volume up, keep the mic uncovered)")
for f in (200, 800, 1800):
    rec = sd.playrec(tone(f).reshape(-1, 1), samplerate=SAMPLE_RATE, channels=1)
    sd.wait()
    peak, speed = freq_to_speed(rec[:, 0])
    got = f"{peak:.0f} Hz" if peak else "nothing"
    print(f"  played {f} Hz -> heard {got}, speed {speed:.2f}")
