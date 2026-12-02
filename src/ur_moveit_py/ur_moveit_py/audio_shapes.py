"""Audio -> frequency bands -> pen strokes 

drawings:
  mandala_strokes   One ring per time slice of the song.Inner ring = start of the song.
  spectrum_strokes  A bar chart, one bar per frequency band, like the
                    equalizer display on a stereo.
  fft_line_strokes  The spectrum as one continuous line graph with axes
  fft_mandala_strokes  The same spectrum as straight spokes from the center,
                    mirrored and repeated around a circle.
"""
import copy
import sys
import wave

import numpy as np

SAMPLE_RATE = 44100
PEN_LIFT = 0.01            # m, raise the pen this much between strokes

#  audio in

def parse_args():
    """Return (wav_path or None, preview_only)."""
    try:
        from rclpy.utilities import remove_ros_args
        args = remove_ros_args(sys.argv)[1:]
    except ImportError:          # previewing on a machine without ROS
        args = sys.argv[1:]
    files = [a for a in args if not a.startswith("-")]
    return (files[0] if files else None), ("--preview" in args)


def record_mic(seconds: float):
    import sounddevice as sd
    print(f"Listening for {seconds:.0f}s... play your song now.")
    audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                   channels=1, dtype="float64")
    sd.wait()
    return audio[:, 0], SAMPLE_RATE


def load_wav(path: str):
    """Read a 8/16/32-bit PCM WAV, mix to mono, scale to -1..1."""
    with wave.open(path, "rb") as w:
        sr, n_ch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    if width not in (1, 2, 4):
        raise ValueError("Only 8/16/32-bit WAV supported. Re-export as 16-bit.")
    data = np.frombuffer(raw, dtype={1: np.uint8, 2: np.int16, 4: np.int32}[width])
    data = data.astype(np.float64)
    if width == 1:
        data -= 128.0
    data = data.reshape(-1, n_ch).mean(axis=1)
    peak = np.abs(data).max()
    return (data / peak if peak > 0 else data), sr


def get_audio(mic_seconds: float):
    """Returns (audio, sample_rate, preview_only)."""
    path, preview_only = parse_args()
    audio, sr = load_wav(path) if path else record_mic(mic_seconds)
    print(f"Got {len(audio) / sr:.1f}s of audio at {sr} Hz.")
    return audio, sr, preview_only


def band_energies(audio, sr, edges):
    """Energy in each band [edges[i], edges[i+1]) using one FFT."""
    spec = np.abs(np.fft.rfft(audio * np.hanning(len(audio)))) ** 2
    freqs = np.fft.rfftfreq(len(audio), d=1.0 / sr)
    return np.array([spec[(freqs >= lo) & (freqs < hi)].sum()
                     for lo, hi in zip(edges[:-1], edges[1:])])

# mandala

MANDALA_BANDS = [60, 250, 1000, 4000, 8000]    # Hz: bass, low-mid, high-mid, treble
BAND_NAMES = ["bass", "low-mid", "high-mid", "treble"]
SYMMETRY = 6               # every ring repeats 6 times around the circle
PETALS = [1, 2, 3, 4]      # x SYMMETRY -> bass = 6 broad petals, treble = 24 ripples
N_RINGS = 6                # one ring per time slice of the song
R_MIN, R_MAX = 0.008, 0.040        # m, innermost and outermost ring radius
CENTER = (-0.05, -0.05)    # m from start; keeps it inside the square's area
POINTS_PER_RING = 240


def mandala_strokes(audio, sr):
    chunks = np.array_split(audio, N_RINGS)
    energy = np.array([band_energies(c, sr, MANDALA_BANDS) for c in chunks])
    loud = energy.sum(axis=1)
    loud = loud / (loud.max() + 1e-12)                          # 0..1 per ring
    mix = energy / (energy.sum(axis=1, keepdims=True) + 1e-12)  # rows sum to 1

    spacing = (R_MAX - R_MIN) / (N_RINGS - 1)
    theta = np.linspace(0.0, 2 * np.pi, POINTS_PER_RING + 1)   # closed loop
    cx, cy = CENTER
    strokes, info = [], []
    for i in range(N_RINGS):
        base = R_MIN + i * spacing
        depth = 0.45 * spacing * (0.3 + 0.7 * loud[i])   # never bigger than half the gap
        twist = i * np.pi / SYMMETRY                     # rotate each ring half a petal
        wobble = sum(w * np.cos(SYMMETRY * k * (theta - twist))
                     for w, k in zip(mix[i], PETALS))   # stays within -1..1
        r = base + depth * wobble
        strokes.append(list(zip(cx + r * np.cos(theta), cy + r * np.sin(theta))))
        info.append(f"Ring {i + 1}: loudness {loud[i]:.2f}, mostly "
                    f"{BAND_NAMES[int(np.argmax(mix[i]))]}")
    return strokes, info

#spectrum bars

N_BARS = 12
SPECTRUM_RANGE = (60.0, 8000.0)    # Hz, split into N_BARS log-spaced bands
TILT_DB_PER_OCTAVE = 3.0   # music gets quieter higher up; this evens it out
DB_RANGE = 40.0            # bars show the top 40 dB; anything quieter = shortest bar
BAR_W, BAR_GAP = 0.006, 0.003      # m
MIN_H, MAX_H = 0.004, 0.060        # m
ORIGIN = (-0.01, -0.01)    # m from start: baseline corner; bars grow toward the base


def spectrum_strokes(audio, sr):
    edges = np.geomspace(*SPECTRUM_RANGE, N_BARS + 1)
    db = 10 * np.log10(band_energies(audio, sr, edges) + 1e-20)
    octaves = np.log2(np.sqrt(edges[:-1] * edges[1:]) / edges[0])
    db += TILT_DB_PER_OCTAVE * octaves
    norm = np.clip((db - (db.max() - DB_RANGE)) / DB_RANGE, 0.0, 1.0)
    heights = MIN_H + norm * (MAX_H - MIN_H)

    ox, oy = ORIGIN
    width = N_BARS * BAR_W + (N_BARS - 1) * BAR_GAP
    y_low = oy - width      # low pitch on the left when you stand across the table
    strokes = [[(ox, y_low), (ox, oy)]]                          # baseline
    info = []
    for i, h in enumerate(heights):
        y0 = y_low + i * (BAR_W + BAR_GAP)
        y1 = y0 + BAR_W
        strokes.append([(ox, y0), (ox - h, y0), (ox - h, y1), (ox, y1)])
        info.append(f"{edges[i]:6.0f}-{edges[i + 1]:<6.0f} Hz  bar {h * 100:.1f} cm")
    return strokes, info

#  FFT line spectrum (NTi style)

BLOCK_LENGTH = 4096        # samples per FFT block (power of 2)
LINE_RANGE = (50.0, 10000.0)       # Hz shown on the drawing


def averaged_spectrum(audio, sr, block=BLOCK_LENGTH):
    if len(audio) < block:
        audio = np.pad(audio, (0, block - len(audio)))
    win = np.hanning(block)
    hop = block // 2
    starts = range(0, len(audio) - block + 1, hop)
    power = np.mean([np.abs(np.fft.rfft(audio[s:s + block] * win)) ** 2
                     for s in starts], axis=0)
    return np.fft.rfftfreq(block, d=1.0 / sr), power


def log_spectrum(audio, sr, n_points):
    """Spectrum level (0..1) at n_points log-spaced frequencies."""
    freqs, power = averaged_spectrum(audio, sr)
    edges = np.geomspace(*LINE_RANGE, n_points + 1)
    centers = np.sqrt(edges[:-1] * edges[1:])
    level = []
    for lo, hi, c in zip(edges[:-1], edges[1:], centers):
        m = (freqs >= lo) & (freqs < hi)
        level.append(power[m].mean() if m.any() else np.interp(c, freqs, power))
    db = 10 * np.log10(np.array(level) + 1e-20)
    db += TILT_DB_PER_OCTAVE * np.log2(centers / centers[0])
    norm = np.clip((db - (db.max() - DB_RANGE)) / DB_RANGE, 0.0, 1.0)
    return centers, norm


LINE_POINTS = 120          # points along the spectrum line
GRAPH_W, GRAPH_H = 0.10, 0.06      # m: frequency axis length, level axis height
TICK = 0.003               # m, tick mark length under the frequency axis


def fft_line_strokes(audio, sr):
    """Axes + ticks at 100 Hz, 1 kHz, 10 kHz + the spectrum as one line."""
    centers, norm = log_spectrum(audio, sr, LINE_POINTS)
    ox, oy = ORIGIN
    lo, hi = np.log10(LINE_RANGE[0]), np.log10(LINE_RANGE[1])

    y_low = oy - GRAPH_W    # low pitch on the left when you stand across the table

    def y_of(f):            # frequency -> position along the axis
        return y_low + (np.log10(f) - lo) / (hi - lo) * GRAPH_W

    strokes = [[(ox - GRAPH_H, y_low), (ox, y_low), (ox, oy)]]   # L-shaped axes
    for f in (100, 1000, 10000):
        if LINE_RANGE[0] <= f <= LINE_RANGE[1]:
            strokes.append([(ox, y_of(f)), (ox + TICK, y_of(f))])
    strokes.append([(ox - (0.002 + n * (GRAPH_H - 0.002)), y_of(f))
                    for f, n in zip(centers, norm)])
    # Peaks = points louder than both neighbors, so one peak isn't counted twice.
    padded = np.concatenate([[-1.0], norm, [-1.0]])
    is_peak = (norm > padded[:-2]) & (norm >= padded[2:])
    order = np.argsort(np.where(is_peak, norm, -1.0))[::-1][:3]
    peaks = [centers[i] for i in order if is_peak[i]]
    info = ["Loudest peaks: " + ", ".join(f"{p:.0f} Hz" for p in peaks)]
    return strokes, info

# FFT mandala (straight spokes)
# from the middle: louder = longer. One "slice" holds low -> high pitch and
# then mirrors back high -> low, and the slice repeats SYMMETRY times around.

SPOKES_PER_HALF = 8        # frequencies per half-slice (more = denser near the hub)
R_IN = 0.008               # m, hub so ~100 lines don't pile ink into one
R_OUT = 0.040              # m, longest spoke
DRAW_OUTLINE = True        

def fft_mandala_strokes(audio, sr):
    centers, norm = log_spectrum(audio, sr, SPOKES_PER_HALF)
    lengths = np.concatenate([norm, norm[::-1]])          # mirror inside each slice
    n_spokes = SYMMETRY * len(lengths)
    angles = np.arange(n_spokes) * 2 * np.pi / n_spokes
    radii = R_IN + np.tile(lengths, SYMMETRY) * (R_OUT - R_IN)
    cx, cy = CENTER

    def at(r, a):
        return (cx + r * np.cos(a), cy + r * np.sin(a))

    # One continuous zigzag: hub -> tip -> back to hub -> next hub point -> ...
    spokes = []
    for r, a in zip(radii, angles):
        spokes += [at(R_IN, a), at(r, a), at(R_IN, a)]
    spokes.append(at(R_IN, 0.0))
    strokes = [spokes]
    if DRAW_OUTLINE:
        tips = [at(r, a) for r, a in zip(radii, angles)]
        strokes.append(tips + [tips[0]])
    info = [f"{n_spokes} spokes, {SYMMETRY}-fold symmetry",
            "Spoke lengths (low -> high pitch): "
            + " ".join(f"{n:.2f}" for n in norm)]
    return strokes, info

# strokes -> robot


def strokes_to_waypoints(start, strokes):
    """Pen down = start height. Lift, travel, lower between strokes."""
    def pose(dx, dy, dz=0.0):
        p = copy.deepcopy(start)
        p.position.x += dx
        p.position.y += dy
        p.position.z += dz
        return p

    waypoints, pen = [], (0.0, 0.0)
    for stroke in strokes:
        waypoints.append(pose(*pen, PEN_LIFT))           # lift
        waypoints.append(pose(*stroke[0], PEN_LIFT))     # travel above next start
        waypoints += [pose(x, y) for x, y in stroke]     # lower and draw
        pen = stroke[-1]
    waypoints.append(pose(*pen, PEN_LIFT))               # lift at the end
    return waypoints


def preview(strokes, filename, title):
    """ Units: cm from the start pose."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 5))
    for s in strokes:
        xs, ys = zip(*s)
        ax.plot(np.array(ys) * 100, -np.array(xs) * 100, color="#3C3489", lw=1.2)
    ax.plot(0, 0, "o", color="#1D9E75")
    ax.annotate("start", (0, 0), textcoords="offset points", xytext=(6, 4))
    ax.set_aspect("equal")
    ax.set_xlabel("y offset (cm)")
    ax.set_ylabel("-x offset (cm), robot base is up")
    ax.set_title(title)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    print(f"Saved preview to {filename}")
