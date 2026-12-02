"""Preview the live spiral without ROS or the arm.

Feeds a pitch source through the same spiral generator the robot will use,
prints stats, and writes a real-size SVG (print at 100% to compare with paper).

Run:
    pixi run python test_spiral.py steps            # low/high alternating, with a silent gap
    pixi run python test_spiral.py sweep            # 100 -> 2000 Hz glide
    pixi run python test_spiral.py clip.wav         # a real song clip (PCM .wav)
Options: --seconds 30  --speed 3.5 (pen cm/s, sets time per segment)  --out file.svg
Tuning:  --band 200 1000 (Hz range mapped to wobble 0..1)  --window 0.2 (seconds analysed per reading)
    e.g. pixi run python test_spiral.py mozart.wav --band 200 1000 --window 0.2
"""
import argparse
import math
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src", "ur_moveit_py"))
from ur_moveit_py import spiral as sp  # noqa: E402
from ur_moveit_py.audio_analysis import FREQ_HI, FREQ_LO, dominant_frequency, pitch_to_n  # noqa: E402

WINDOW = 0.5               # default seconds of audio analysed per reading (same as the live plan)


def steps_source(t):
    """Low/high alternating every 3 s, silent from 18 to 20 s."""
    if 18.0 <= t < 20.0:
        return None
    return 150.0 if int(t // 3) % 2 == 0 else 1500.0


def sweep_source(seconds):
    return lambda t: 100.0 * (20.0 ** min(1.0, t / seconds))


def wav_source(path, window, lo, hi):
    with wave.open(path, "rb") as w:
        rate, ch, width, frames = w.getframerate(), w.getnchannels(), w.getsampwidth(), w.getnframes()
        raw = w.readframes(frames)
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(width)
    if dtype is None:
        sys.exit(f"{path}: {8 * width}-bit samples not supported; export as 16-bit PCM .wav")
    data = np.frombuffer(raw, dtype=dtype).astype(np.float64)
    if width == 1:
        data = (data - 128.0) / 128.0
    else:
        data /= float(np.iinfo(dtype).max)
    data = data.reshape(-1, ch).mean(axis=1)
    length = len(data) / rate
    print(f"{path}: {length:.1f} s, {rate} Hz, {ch} channel(s)")

    def source(t):
        end = int(t * rate)
        start = max(0, end - int(window * rate))
        if t > length or end - start < rate * 0.05:
            return None
        return dominant_frequency(data[start:end], rate, lo, hi)
    return source, length


def run(source, seconds, speed, window, lo, hi):
    """Drive the spiral like the live loop: one reading, one segment, repeat."""
    spiral = sp.Spiral()
    seg_time = sp.SEGMENT_LENGTH / speed
    segments, t = [], 0.0
    while t < seconds and not spiral.done:
        freq = source(t + window)          # reading taken once the first window has filled
        n = pitch_to_n(freq, lo, hi)
        pts = spiral.next_segment(n)
        if not pts:
            break
        segments.append((t, freq, n, pts))
        t += seg_time
    return spiral, segments


def min_gap_between_turns(points):
    """Smallest distance between points at least 3/4 turn apart."""
    p = np.array(points)
    ang = np.unwrap(np.arctan2(p[:, 1], p[:, 0]))
    best = math.inf
    for i in range(0, len(p), 4):
        older = ang <= ang[i] - 1.5 * math.pi
        if older.any():
            best = min(best, float(np.min(np.hypot(*(p[older] - p[i]).T))))
    return best


def color(n):
    if n is None:
        return "#B4B2A9"
    lo, hi = np.array([0x37, 0x8A, 0xDD]), np.array([0xD8, 0x5A, 0x30])
    c = (lo + (hi - lo) * n).astype(int)
    return "#%02X%02X%02X" % tuple(c)


def write_svg(path, label, segments, seconds):
    half = 80.0                                      # mm from centre to edge
    strip_y, strip_h = 2 * half + 6, 12.0
    height = strip_y + strip_h + 14
    mm = lambda x, y: (half + x * 1000.0, half - y * 1000.0)   # noqa: E731
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{2 * half}mm" height="{height}mm" '
           f'viewBox="0 0 {2 * half} {height}" font-family="sans-serif">',
           '<rect width="100%" height="100%" fill="#fff"/>',
           f'<circle cx="{half}" cy="{half}" r="{sp.MAX_RADIUS * 1000}" fill="none" stroke="#bbb" '
           'stroke-width="0.3" stroke-dasharray="2 2"/>',
           f'<text x="2" y="5" font-size="3.5" fill="#444">{label}</text>',
           f'<text x="2" y="{2 * half - 2}" font-size="3" fill="#888">dashed circle = max radius '
           f'{sp.MAX_RADIUS * 100:.0f} cm. Print at 100% for real size.</text>']
    prev_end = None
    for _, _, n, pts in segments:
        chain = ([prev_end] if prev_end else []) + pts
        d = " ".join("%.2f,%.2f" % mm(x, y) for x, y in chain)
        out.append(f'<polyline points="{d}" fill="none" stroke="{color(n)}" stroke-width="0.8" '
                   'stroke-linejoin="round" stroke-linecap="round"/>')
        prev_end = pts[-1]
    # Pitch timeline: one bar per segment, height = n.
    w = 2 * half - 4
    out.append(f'<rect x="2" y="{strip_y}" width="{w}" height="{strip_h}" fill="none" stroke="#ccc" stroke-width="0.2"/>')
    for t, freq, n, _ in segments:
        x = 2 + w * t / seconds
        bw = max(0.3, w / max(1, len(segments)) - 0.4)
        bh = strip_h * (n if n is not None else 0.05)
        out.append(f'<rect x="{x:.2f}" y="{strip_y + strip_h - bh:.2f}" width="{bw:.2f}" '
                   f'height="{bh:.2f}" fill="{color(n)}"/>')
    out.append(f'<text x="2" y="{strip_y + strip_h + 5}" font-size="3" fill="#888">pitch per segment over '
               f'{seconds:.0f} s (blue = low, orange = high, grey = silence)</text>')
    out.append("</svg>")
    with open(path, "w") as f:
        f.write("\n".join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", nargs="?", default="steps", help="steps, sweep, or a .wav file")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--speed", type=float, default=3.5, help="pen speed in cm/s (time per segment)")
    ap.add_argument("--band", type=float, nargs=2, metavar=("LO", "HI"), default=[FREQ_LO, FREQ_HI],
                    help="frequency range in Hz mapped to wobble 0..1 (default 100 2000)")
    ap.add_argument("--window", type=float, default=WINDOW, help="seconds of audio per reading (default 0.5)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    seconds = args.seconds
    lo, hi = args.band
    if not 0 < lo < hi:
        sys.exit("--band needs 0 < LO < HI")
    if args.source == "steps":
        source, label = steps_source, "steps: 150 / 1500 Hz every 3 s, silent 18-20 s"
    elif args.source == "sweep":
        source, label = sweep_source(seconds), "sweep: 100 -> 2000 Hz"
    else:
        source, length = wav_source(args.source, args.window, lo, hi)
        seconds = min(seconds, length)
        label = os.path.basename(args.source)
    tuned = (lo, hi) != (FREQ_LO, FREQ_HI) or args.window != WINDOW
    settings = f"band {lo:g}-{hi:g} Hz, window {args.window:g} s"
    label = f"{label}  ({settings})"
    stem = os.path.splitext(os.path.basename(args.source))[0]
    suffix = f"_{lo:g}-{hi:g}_w{args.window:g}" if tuned else ""
    out = args.out or f"spiral_{stem}{suffix}.svg"

    spiral, segments = run(source, seconds, args.speed / 100.0, args.window, lo, hi)
    points = [p for *_, pts in segments for p in pts]
    travel = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    reached = spiral.base_radius(spiral.theta)
    print(f"segments:          {len(segments)} (about {sp.SEGMENT_LENGTH / (args.speed / 100):.1f} s each)")
    print(f"pen travel:        {travel * 100:.0f} cm (~{travel / (args.speed / 100):.0f} s at {args.speed} cm/s)")
    print(f"radius reached:    {reached * 100:.1f} cm of {sp.MAX_RADIUS * 100:.0f} cm"
          + ("  (spiral full: stopped early)" if spiral.done else ""))
    print(f"min gap, turns:    {min_gap_between_turns(points) * 1000:.1f} mm (design minimum {sp.MIN_GAP * 1000:.1f} mm)")
    print(f"waypoints/segment: {len(points) / max(1, len(segments)):.0f}")
    ns = [n for _, _, n, _ in segments if n is not None]
    print(f"settings:          {settings}")
    if ns:
        print(f"wobble range (n):  {min(ns):.2f} to {max(ns):.2f}  (0 = shallowest, 1 = deepest; wider = more contrast)")
    print("readings:          " + " ".join("-" if f is None else f"{f:.0f}" for _, f, _, _ in segments))
    write_svg(out, label, segments, seconds)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
