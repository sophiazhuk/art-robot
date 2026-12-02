"""Pitch -> LEDs on a breadboard (through an Arduino over USB).
"""
import glob
import os
import time

import numpy as np

SAMPLE_RATE = 44100
FREQ_LO = 100.0            # Hz -> 1 LED
FREQ_HI = 2000.0           # Hz -> all 15 LEDs
N_BAR = 16                 # must match N in pitch_leds.ino
LIVE_WINDOW = 4096         # samples per live FFT (about 0.09 s)
LIVE_GATE = 0.01           
BAUD = 115200


def peak_frequency(audio, sr=SAMPLE_RATE):
    """FFT, loudest frequency between FREQ_LO and FREQ_HI.
    Returns None if there's no sound in that band."""
    mag = np.abs(np.fft.rfft(audio * np.hanning(len(audio))))
    freqs = np.fft.rfftfreq(len(audio), d=1.0 / sr)
    band = (freqs >= FREQ_LO) & (freqs <= FREQ_HI)
    if not band.any() or mag[band].max() < 1e-6:
        return None
    return freqs[band][np.argmax(mag[band])]


def pitch_to_norm(peak):
    return float(np.log(peak / FREQ_LO) / np.log(FREQ_HI / FREQ_LO))


def bar_level(norm):
    """0..1 -> 1..N_BAR LEDs lit. (0 LEDs is kept if nothing is heard.)"""
    return 1 + int(round(np.clip(norm, 0.0, 1.0) * (N_BAR - 1)))


def live_level(recent, sr=SAMPLE_RATE):
    if np.sqrt(np.mean(recent ** 2)) < LIVE_GATE:
        return 0
    peak = peak_frequency(recent, sr)
    return 0 if peak is None else bar_level(pitch_to_norm(peak))


# the Arduino

def wait_until_ready(ser, timeout=6.0):
    buf = b""
    deadline = time.time() + timeout
    while time.time() < deadline and b"ready" not in buf:
        buf += ser.read(64)
        time.sleep(0.05)
    ser.reset_input_buffer()



def find_led_port():
    """LED: The Arduino's USB port. Linux: /dev/ttyACM0. Mac: /dev/cu.usbmodem...
    Set LED_PORT to override, e.g. LED_PORT=/dev/cu.usbmodem14101"""
    if os.environ.get("LED_PORT"):
        return os.environ["LED_PORT"]
    for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*", "/dev/cu.usbmodem*", "/dev/cu.usbserial*"):
        found = sorted(glob.glob(pattern))
        if found:
            return found[0]
    return "/dev/ttyACM0"


LED_PORT = find_led_port()


class Leds:
    def __init__(self, port=LED_PORT):
        self.ser = None
        self.last_level = None
        self.last_mask = None
        try:
            import serial
            self.ser = serial.Serial(port, BAUD, timeout=0)
            wait_until_ready(self.ser)  # opening the port restarts the Arduino
        except Exception as e:         # no pyserial
            print(f"LEDs disabled ({e}). Running without them.")

    def _send(self, text):
        if self.ser is None:
            return
        try:
            self.ser.write((text + "\n").encode())
        except Exception as e:
            print(f"Lost the LED board ({e}). Running without it.")
            self.ser = None

    def level(self, n):
        if n != self.last_level:       # only send changes, keeps USB quiet
            self._send(f"L{n}")
            self.last_level = n

    def frame(self, mask):
        if mask != self.last_mask:     # only send changes
            self._send(f"F{mask:05X}")
            self.last_mask = mask

    def state(self, s):
        self._send(f"S{s}")

    def close(self):
        if self.ser is not None:
            self.ser.close()           # LEDs keep showing their last state


def record_with_live_leds(seconds, leds, sr=SAMPLE_RATE):
    import sounddevice as sd

    blocks = []

    def callback(indata, frames, time_info, status):   # runs on the audio thread
        blocks.append(indata[:, 0].astype(np.float64))

    needed = None if seconds is None else int(seconds * sr)
    leds.state("R")
    with sd.InputStream(samplerate=sr, channels=1, dtype="float32",
                        blocksize=1024, callback=callback):
        while needed is None or sum(map(len, blocks)) < needed:
            time.sleep(0.05)
            if blocks:
                recent = np.concatenate(blocks[-(LIVE_WINDOW // 1024):])
                leds.level(live_level(recent, sr))
            if needed is None and len(blocks) > 200:
                del blocks[:-8]                        
    audio = np.concatenate(blocks)
    return audio if needed is None else audio[:needed]


def main():
    leds = Leds()
    print("Live pitch meter. Hum low, then high. Ctrl+C to stop.")
    try:
        record_with_live_leds(None, leds)
    except KeyboardInterrupt:
        pass
    finally:
        leds.state("O")
        leds.close()


if __name__ == "__main__":
    main()
