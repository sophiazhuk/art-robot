"""Spiral geometry for live drawing. Pure math, no ROS.

The pen follows an Archimedean spiral outward from START_RADIUS. Pitch
controls a radial wobble on top of it: low notes give long, shallow waves,
high notes give short, deep ones. Each call to next_segment() returns about
SEGMENT_LENGTH of pen travel (~1 s at drawing speed), shaped by the pitch
heard right now. Angle and wobble phase carry over between segments, and the
wobble depth ramps from the previous value, so segments join without kinks.

All distances are meters, in the same frame as the center you pass in.
"""
import math

START_RADIUS = 0.015       # skip the tiny inner turns, where wobble is unreadable
MAX_RADIUS = 0.065         # stop here: a 13 cm circle (fits ~25 s clips on letter paper)
SPACING = 0.012            # base radius gained per full turn
AMP_LO = 0.001             # wobble depth (either side of the base spiral) at n = 0
AMP_HI = 0.0045            # ... at n = 1
DENS_LO = 30.0             # wobble waves per meter of spiral at n = 0 (0.3 / cm)
DENS_HI = 150.0            # ... at n = 1 (1.5 / cm)
SEGMENT_LENGTH = 0.035     # pen travel per segment; ~1 s at ~3.5 cm/s
POINT_STEP = 0.0005        # spacing of output points along the base spiral
RAMP_FRACTION = 0.3        # wobble depth reaches its new value this far into a segment

# Neighbouring turns must never touch: deepest inward wobble of one turn vs
# deepest outward wobble of the turn inside it.
MIN_GAP = SPACING - 2 * AMP_HI
assert MIN_GAP > 0, "SPACING must exceed 2 * AMP_HI or turns will cross"


class Spiral:
    def __init__(self, cx: float = 0.0, cy: float = 0.0):
        self.cx = cx
        self.cy = cy
        self.theta = 0.0          # angle walked so far, radians
        self.phase = 0.0          # wobble phase, radians
        self.amp = 0.0            # current wobble depth, meters
        self.done = False

    def base_radius(self, theta: float) -> float:
        return START_RADIUS + SPACING * theta / (2.0 * math.pi)

    def point(self, theta: float, radius: float) -> tuple[float, float]:
        return (self.cx + radius * math.cos(theta), self.cy + radius * math.sin(theta))

    def start_point(self) -> tuple[float, float]:
        """Where the pen goes down: the start of the spiral, no wobble."""
        return self.point(0.0, START_RADIUS)

    def next_segment(self, n: float | None) -> list[tuple[float, float]]:
        """Next ~SEGMENT_LENGTH of pen travel for pitch `n` (0..1), or None for silence.

        Silence keeps the spiral going with the wobble fading out. Returns an
        empty list once the spiral has reached MAX_RADIUS.
        """
        if self.done:
            return []
        if n is None:
            target_amp, density = 0.0, DENS_LO
        else:
            n = min(1.0, max(0.0, n))
            target_amp = AMP_LO + (AMP_HI - AMP_LO) * n
            density = DENS_LO + (DENS_HI - DENS_LO) * n

        start_amp = self.amp
        ramp_len = RAMP_FRACTION * SEGMENT_LENGTH
        dr_dtheta = SPACING / (2.0 * math.pi)

        prev = self.point(self.theta, self.base_radius(self.theta) + self.amp * math.sin(self.phase))
        points = []
        travelled = 0.0
        while travelled < SEGMENT_LENGTH:
            base = self.base_radius(self.theta)
            if base + AMP_HI >= MAX_RADIUS:
                self.done = True
                break
            # Advance POINT_STEP along the base spiral.
            self.theta += POINT_STEP / math.hypot(base, dr_dtheta)
            self.phase += 2.0 * math.pi * density * POINT_STEP
            ramp = min(1.0, travelled / ramp_len) if ramp_len > 0 else 1.0
            self.amp = start_amp + (target_amp - start_amp) * ramp
            p = self.point(self.theta, self.base_radius(self.theta) + self.amp * math.sin(self.phase))
            travelled += math.dist(prev, p)   # real pen travel, wobble included
            points.append(p)
            prev = p
        return points
