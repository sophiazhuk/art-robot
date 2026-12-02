"""reactive LED strip
Board order:
    clear "check"  on while sound is playing
    clear "beat"   flashes on every beat
    4 blue (treble), 4 green (high-mids), 4 yellow (low-mids), 4 red (bass)
    
While it runs, type a number to switch effect:
    1 eq       each color is a mini equalizer with a falling peak dot
    2 center   loudness bursts out from the middle, like a VU meter
    3 beat     every bass hit fires a comet that races red -> blue
    4 pitch    one dot slides to the loudest pitch, with a short tail
    5 flow     a river of light: loud moments scroll along the strip
    6 sparkle  random twinkles, more where that color's band is loud
    7 chase    a block of light runs around; louder = faster, beat = turn around
    0 auto     change effect every 15 s
Ctrl+C to stop.
"""
import glob
import os
import sys
import threading
import time
import wave
from collections import deque

import numpy as np

SAMPLE_RATE = 44100
N = 16                     # strip LEDs, index 0 = red (bass)- 15 = blue 
GROUP = 4                  # LEDs per color
BLOCK = 1024               # new samples per update: ~43 updates a second
WINDOW = 2048              # samples per FFT (~0.05 s)
BANDS = [(40, 250), (250, 1000), (1000, 4000), (4000, 12000)]   # Hz: red, yellow, green, blue
PITCH_RANGE = (100.0, 2000.0)      # Hz mapped along the strip in the "pitch" effect
GATE = 0.004               # quieter than this (RMS) = silence
CHECK_BIT, BEAT_BIT = 16, 17
MODES = ["eq", "center", "beat", "pitch", "flow", "sparkle", "chase"]
AUTO_SECONDS = 15


# sound sources
def load_wav(path):
    with wave.open(os.path.expanduser(path), "rb") as w:
        sr, ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width not in (1, 2, 4):
        raise SystemExit("Only 8/16/32-bit WAV files. Re-export the song as 16-bit WAV.")
    x = np.frombuffer(raw, dtype={1: np.uint8, 2: np.int16, 4: np.int32}[width]).astype(np.float64)
    if width == 1:
        x -= 128
    x = x.reshape(-1, ch).mean(axis=1)
    return (0.8 * x / max(np.abs(x).max(), 1e-9)).astype(np.float32), sr


def demo_beat(seconds=16.0, sr=SAMPLE_RATE):
    """Kick, bass, melody and hi-hat at 120 bpm; loud and quiet halves so effects change."""
    t = np.arange(int(seconds * sr)) / sr
    out = np.zeros_like(t)
    rng = np.random.default_rng(1)
    melody = [523, 659, 784, 1047, 784, 659, 523, 392, 587, 698, 880, 1175, 1397, 1175, 880, 698]
    for k, b in enumerate(np.arange(0, seconds, 0.5)):
        m = (t >= b) & (t < b + 0.25)
        tt = t[m] - b
        out[m] += 0.9 * np.sin(2 * np.pi * (45 + 100 * np.exp(-tt * 30)) * tt) * np.exp(-tt * 14)
        m = (t >= b) & (t < b + 0.4)
        out[m] += 0.3 * np.sign(np.sin(2 * np.pi * [55, 55, 73.4, 49][(k // 4) % 4] * (t[m] - b))) \
            * np.exp(-(t[m] - b) * 4)
        h = (t >= b + 0.25) & (t < b + 0.3)
        out[h] += 0.15 * rng.standard_normal(h.sum())
    for k, b in enumerate(np.arange(0, seconds, 0.25)):
        m = (t >= b) & (t < b + 0.22)
        out[m] += 0.2 * np.sin(2 * np.pi * melody[k % 16] * (t[m] - b)) * np.exp(-(t[m] - b) * 6)
    out *= np.where((t % 8) < 6, 1.0, 0.45)            # every 8 s: 2 s of quieter "breakdown"
    return (0.8 * out / np.abs(out).max()).astype(np.float32), sr


class Audio:
    """Keeps the new samples from sound source"""

    def __init__(self, source):
        import sounddevice as sd
        self.buf = np.zeros(WINDOW)
        self.lock = threading.Lock()
        self.fresh = threading.Event()
        self.done = False
        if source is None:
            # List them: pixi run python -m sounddevice  
            mic = os.environ.get("MIC", "").strip()
            mic = int(mic) if mic.isdigit() else (mic or None)
            try:                         # the mic's own rate: many USB mics only do 48000
                self.sr = int(sd.query_devices(mic, "input")["default_samplerate"])
            except Exception:
                self.sr = SAMPLE_RATE
            self.name, self.loop = f"microphone ({mic or 'default'}, {self.sr} Hz)", False
            # live streams only accept float32; converted to float64 in _push
            self.stream = sd.InputStream(device=mic, samplerate=self.sr, channels=1, dtype="float32",
                                         blocksize=BLOCK, callback=self._mic)
            return
        if source == "demo":
            self.data, self.sr = demo_beat()
            self.name, self.loop = "demo beat (loops)", True
        elif source.startswith("tone:"):
            self.sr = SAMPLE_RATE
            t = np.arange(self.sr * 2) / self.sr
            self.data = (0.5 * np.sin(2 * np.pi * float(source[5:]) * t)).astype(np.float32)
            self.name, self.loop = f"{source[5:]} Hz tone (loops)", True
        else:
            self.data, self.sr = load_wav(source)
            self.name, self.loop = os.path.basename(source), False
        self.pos = 0
        self.stream = sd.OutputStream(samplerate=self.sr, channels=1, dtype="float32",
                                      blocksize=BLOCK, callback=self._speaker)

    def _push(self, x):
        with self.lock:
            self.buf = np.concatenate([self.buf, x.astype(np.float64)])[-WINDOW:]
        self.fresh.set()

    def _mic(self, indata, frames, time_info, status):
        self._push(indata[:, 0])

    def _speaker(self, outdata, frames, time_info, status):
        if self.loop and self.pos + frames > len(self.data):
            self.pos = 0
        chunk = self.data[self.pos:self.pos + frames]
        self.pos += frames
        if len(chunk) < frames:
            chunk = np.pad(chunk, (0, frames - len(chunk)))
            self.done = True
        outdata[:, 0] = chunk
        self._push(chunk)                  

    def latest(self):
        self.fresh.wait(0.1)
        self.fresh.clear()
        with self.lock:
            return self.buf.copy()


#syncing with the FFT

class Analyzer:
    """Each update: 4 band levels (0..1), overall loudness (0..1), beat yes/no, loudest pitch."""

    def __init__(self, sr):
        self.sr = sr
        self.window = np.hanning(WINDOW)
        self.freqs = np.fft.rfftfreq(WINDOW, d=1.0 / sr)
        self.masks = [(self.freqs >= lo) & (self.freqs < hi) for lo, hi in BANDS]
        self.pitch_band = (self.freqs >= PITCH_RANGE[0]) & (self.freqs <= PITCH_RANGE[1])
        self.average = None
        self.level = np.zeros(len(BANDS))
        self.loud_peak = 1e-6
        self.loudness = 0.0
        self.bass = deque(maxlen=43)
        self.last_beat = 0.0
        self.sound = False

    def update(self, x, now):
        rms = float(np.sqrt(np.mean(x ** 2)))
        self.sound = rms >= GATE
        power = np.abs(np.fft.rfft(x * self.window)) ** 2
        energy = np.array([power[m].sum() for m in self.masks])

        # each band vs its own last-second average: steady sound ~40%, a hit 2.5x louder = 100%
        if self.average is None:
            self.average = energy.copy()
        self.average = 0.97 * self.average + 0.03 * energy
        raw = np.clip(energy / (self.average + 1e-12) / 2.5, 0, 1) if self.sound else np.zeros(len(BANDS))
        self.level = np.maximum(raw, self.level * 0.85)            # jump up fast, fall slowly

        # overall loudness vs the loudest lately (slowly forgets), for chase / flow speed
        self.loud_peak = max(rms, self.loud_peak * 0.999)
        self.loudness = rms / self.loud_peak if self.sound else 0.0

        avg = np.mean(self.bass) if self.bass else energy[0]
        self.bass.append(energy[0])
        beat = self.sound and energy[0] > 1.6 * avg and now - self.last_beat > 0.15
        if beat:
            self.last_beat = now

        pitch = None
        if self.sound and power[self.pitch_band].max() > 0:
            pitch = self.freqs[self.pitch_band][np.argmax(power[self.pitch_band])]
        return beat, pitch


#the effects

class Effects:
    def __init__(self):
        self.hold = [0.0] * len(BANDS)            # eq: peak dots
        self.comets = []                          # beat: [position, speed]
        self.trail = deque(maxlen=3)              # pitch: last dot positions
        self.dot = (N - 1) / 2
        self.river = deque([False] * N, maxlen=N) 
        self.river_t = 0.0
        self.chase_pos, self.chase_dir = 0.0, 1.0
        self.rng = np.random.default_rng()

    def frame(self, mode, an, beat, pitch, dt):
        lit = [False] * N
        level = an.level

        if mode == "eq":
            for g in range(len(BANDS)):
                n = int(round(level[g] * GROUP))
                self.hold[g] = max(n, self.hold[g] - dt * 6)        # peak dot falls 6 LEDs/s
                for i in range(n):
                    lit[g * GROUP + i] = True
                h = int(self.hold[g])
                if h > n:
                    lit[g * GROUP + h - 1] = True

        elif mode == "center":
            n = level.max() * N / 2                                 # 0..8 LEDs each way
            for i in range(N):
                lit[i] = abs(i - (N - 1) / 2) < n

        elif mode == "beat":
            if beat:
                self.comets.append([-1.0, 15 + 45 * level[0]])      # harder kick = faster comet
            for c in self.comets:
                c[0] += c[1] * dt
                for i in (int(c[0]), int(c[0]) - 1):                # head + tail
                    if 0 <= i < N:
                        lit[i] = True
            self.comets = [c for c in self.comets if c[0] - 1 < N]

        elif mode == "pitch":
            if pitch is not None:
                norm = np.log(pitch / PITCH_RANGE[0]) / np.log(PITCH_RANGE[1] / PITCH_RANGE[0])
                self.dot += (np.clip(norm, 0, 1) * (N - 1) - self.dot) * 0.5   # glide, don't jump
                self.trail.append(int(round(self.dot)))
            elif self.trail:
                self.trail.popleft()
            for i in self.trail:
                lit[i] = True

        elif mode == "flow":
            self.river_t += dt
            while self.river_t >= 0.05:                              # scroll 20 LEDs per second
                self.river_t -= 0.05
                self.river.appendleft(bool(beat) or level.max() > 0.55)
                beat = False
            lit = list(self.river)

        elif mode == "sparkle":
            for i in range(N):
                lit[i] = self.rng.random() < 0.85 * level[i // GROUP] ** 1.5

        elif mode == "chase":
            if beat:
                self.chase_dir = -self.chase_dir                     # every beat: turn around
            self.chase_pos = (self.chase_pos + self.chase_dir * (3 + 40 * an.loudness ** 2) * dt) % N
            for k in range(3):                                       # a 3-LED block
                lit[int(self.chase_pos + k) % N] = an.sound

        return lit


#the Arduino

def find_port():
    if os.environ.get("LED_PORT"):
        return os.environ["LED_PORT"]
    for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*", "/dev/cu.usbmodem*", "/dev/cu.usbserial*"):
        found = sorted(glob.glob(pattern))
        if found:
            return found[0]
    return None


class Leds:
    """One F<hex> line per change: bits 0-15 strip (red end first), 16 check, 17 beat."""

    def __init__(self):
        self.ser, self.last = None, None
        port = find_port()
        if port is None:
            print("No Arduino found: running without LEDs.")
            return
        try:
            import serial
            self.ser = serial.Serial(port, 115200, timeout=0)
            buf, deadline = b"", time.time() + 6.0
            while time.time() < deadline and b"ready" not in buf:   # Arduino restarts on connect
                buf += self.ser.read(64)
                time.sleep(0.05)
            self.ser.reset_input_buffer()
            print(f"Arduino on {port}")
        except Exception as e:
            print(f"Can't open the Arduino ({e}). Close the Serial Monitor? Running without LEDs.")
            self.ser = None

    def frame(self, mask):
        if self.ser is None or mask == self.last:
            return
        try:
            self.ser.write(f"F{mask:05X}\n".encode())
            self.last = mask
        except Exception:
            self.ser = None

    def close(self):
        if self.ser is not None:
            self.frame(0)
            self.ser.close()


# light show for robot

class LightShow:
    """Runs the effects in the background from one sound stream while the arm
    draws, and records from that same stream"""

    def __init__(self):
        source = os.environ.get("AUDIO_SOURCE", "").strip()
        self.mode = os.environ.get("LED_EFFECT", "auto").strip()
        self.leds = Leds()                               # finds the Arduino, waits for "ready"
        self.audio = Audio(None if source in ("", "mic") else source)
        self.sr = self.audio.sr
        print(f"Sound: {self.audio.name}, LED effect: {self.mode}")

        self.recording = None
        push = self.audio._push

        def push_and_record(x):                          # every new block of sound
            push(x)
            if self.recording is not None:
                self.recording.append(np.asarray(x, dtype=np.float64))

        self.audio._push = push_and_record
        self.stop_flag = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        an, fx = Analyzer(self.sr), Effects()
        t0 = last = time.time()
        check_until = beat_until = 0.0
        with self.audio.stream:
            while not self.stop_flag.is_set():
                x = self.audio.latest()
                now = time.time()
                dt, last = now - last, now
                beat, pitch = an.update(x, now)
                mode = self.mode
                if mode not in MODES:                    # "auto": new effect every 15 s
                    mode = MODES[int((now - t0) // AUTO_SECONDS) % len(MODES)]
                lit = fx.frame(mode, an, beat, pitch, dt)
                if an.sound:
                    check_until = now + 0.3
                if beat:
                    beat_until = now + 0.1
                mask = sum(1 << i for i, on in enumerate(lit) if on)
                mask |= (now < check_until) << CHECK_BIT
                mask |= (now < beat_until) << BEAT_BIT
                self.leds.frame(mask)

    def record(self, seconds):
        """The next `seconds` of sound, from the stream the LEDs are reacting to."""
        self.recording = []
        needed = int(seconds * self.sr)
        deadline = time.time() + seconds + 5.0
        while (sum(len(b) for b in self.recording) < needed and time.time() < deadline
               and not self.audio.done):
            time.sleep(0.05)
        blocks, self.recording = self.recording, None
        return np.concatenate(blocks)[:needed] if blocks else np.zeros(1)

    def stop(self):
        self.stop_flag.set()
        self.thread.join(timeout=2.0)
        self.leds.close()                                # all LEDs off




def keyboard(state):
    names = {"0": "auto", **{str(i + 1): m for i, m in enumerate(MODES)}}
    for line in sys.stdin:
        key = line.strip()
        if key in names:
            state["mode"], state["start"] = names[key], time.time()


def main():
    args = sys.argv[1:]
    state = {"mode": "auto", "start": time.time()}
    if "--mode" in args:
        state["mode"] = args[args.index("--mode") + 1]
    if "--demo" in args:
        source = "demo"
    elif "--tone" in args:
        source = "tone:" + args[args.index("--tone") + 1]
    else:
        wavs = [a for a in args if a.lower().endswith(".wav")]
        source = wavs[0] if wavs else None

    leds = Leds()
    audio = Audio(source)
    analyzer = Analyzer(audio.sr)
    effects = Effects()
    threading.Thread(target=keyboard, args=(state,), daemon=True).start()
    print(f"Sound: {audio.name}")
    print("Type 1 eq, 2 center, 3 beat, 4 pitch, 5 flow, 6 sparkle, 7 chase, 0 auto, then Enter.")
    print("Ctrl+C to stop.\n")

    last = time.time()
    check_until = beat_until = 0.0
    try:
        with audio.stream:
            while not audio.done:
                x = audio.latest()
                now = time.time()
                dt, last = now - last, now
                beat, pitch = analyzer.update(x, now)
                mode = state["mode"]
                if mode == "auto":
                    mode = MODES[int((now - state["start"]) // AUTO_SECONDS) % len(MODES)]
                lit = effects.frame(mode, analyzer, beat, pitch, dt)
                if analyzer.sound:
                    check_until = now + 0.3                 # stays on through short gaps
                if beat:
                    beat_until = now + 0.1                  # long enough to see the flash
                check, flash = now < check_until, now < beat_until
                mask = sum(1 << i for i, on in enumerate(lit) if on)
                leds.frame(mask | (check << CHECK_BIT) | (flash << BEAT_BIT))
    except KeyboardInterrupt:
        pass
    finally:
        leds.close()
        print()


if __name__ == "__main__":
    main()
