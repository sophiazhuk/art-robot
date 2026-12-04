"""Live spiral: read the pitch, draw ~1 s of spiral shaped by it, repeat.

    pixi run spiral-center                   # pen hovers over the spiral centre: place the paper
    pixi run mic-test                        # check the mic hears the music (no robot)
    pixi run spiral-live                     # live from the microphone (AUDIO=mic is the default)
    AUDIO=mozart.wav pixi run spiral-live    # play a .wav silently in real time
    AUDIO=sweep pixi run spiral-live         # made-up glide, no file needed

Mic options: MIC=<index or name> picks the device; MIC_SILENCE=0.005 if it reads silent.

AUDIO paths are relative to the repo folder. Ctrl+C once: finish the current
segment (<= ~1 s), lift the pen, exit. Ctrl+C twice: stop now (the pen lift
is still attempted).
"""
import math
import os
import signal
import time

import rclpy
from moveit_msgs.msg import MoveItErrorCodes
from rclpy.signals import SignalHandlerOptions

from ur_moveit_py.audio_analysis import pitch_to_n
from ur_moveit_py.audio_sources import make_source
from ur_moveit_py.drawing import (HOVER, PRESS, SPEED, TABLE_Z, Drawer, at_height,
                                  check_pen_settings, pose_at)
from ur_moveit_py.spiral import MAX_RADIUS, Spiral

# Spiral centre, relative to the ready-pose pen tip (about (0.30, 0.13) in
# base_link). Shifted toward the base so the 13 cm circle stays well inside
# reach. If `pixi run spiral-center` reports a failed reach check, change these.
CENTER_DX = -0.03          # meters
CENTER_DY = 0.0            # meters
MAX_SECONDS = 30.0         # hard limit on drawing time
CENTER_HOVER = 0.005       # spiral-center: pen tip this far above the table
SPIRAL_SPEED = min(1.0, float(os.environ.get("SPIRAL_SPEED", "0.5")))  # spiral drawing speed (fraction of planned); other moves use SPEED


class StopOnCtrlC:
    """First Ctrl+C asks the loop to stop after this segment; the second stops now."""

    def __init__(self, log):
        self.requested = False
        self.log = log

    def __call__(self, signum, frame):
        if self.requested:
            signal.signal(signal.SIGINT, signal.default_int_handler)
            raise KeyboardInterrupt
        self.requested = True
        self.log.warn("Stopping: finishing this segment, then lifting the pen. Ctrl+C again to stop now.")


def go_ready(node, log):
    """Table + pen into the planning scene, move to the ready pose. Returns the pen-tip pose or None."""
    node.add_table()
    node.add_pen()
    log.info("Moving to ready pose...")
    code = node.move_to_ready()
    if code != MoveItErrorCodes.SUCCESS:
        log.error(f"Could not reach ready pose, MoveIt error code {code}")
        return None
    node.settle()
    return node.current_pose()


def spiral_center(start):
    return start.position.x + CENTER_DX, start.position.y + CENTER_DY


def lift(node, return_z, log):
    """Pen straight up to hover height, then up to `return_z`."""
    here = node.current_pose()
    path = [at_height(here, return_z)]
    if here.position.z < TABLE_Z + HOVER - 0.001:       # pen near the paper: straight up to hover first
        path.insert(0, at_height(here, TABLE_Z + HOVER))
    if node.run_path(path, SPEED, "pen up"):
        log.info("Pen up.")
    else:
        log.error("Pen lift failed. Lift the pen with the pendant before the next run.")


def main():
    spec = os.environ.get("AUDIO", "mic")
    try:
        source = make_source(spec)              # bad file / source fails here, before the arm moves
    except (OSError, ValueError, NotImplementedError) as e:
        print(f"AUDIO={spec}: {e}\n(.wav paths are relative to the repo folder)")
        return
    check_pen_settings()
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = Drawer("draw_spiral_live")
    log = node.get_logger()
    stop = StopOnCtrlC(log)
    signal.signal(signal.SIGINT, stop)

    start = None
    lowered = False                             # arm has left the ready height: return it at the end
    segs = []                                   # (plan_s, exec_s, travel_m) per segment
    reason = "not started"
    try:
        start = go_ready(node, log)
        if start is None:
            return
        cx, cy = spiral_center(start)
        spiral = Spiral(cx, cy)
        paper_z, hover_z = TABLE_Z - PRESS, TABLE_Z + HOVER
        x0, y0 = spiral.start_point()
        log.info(f"Audio: {source.name}. Spiral centre ({cx:.3f}, {cy:.3f}), "
                 f"pen down at z={paper_z:.4f} (PRESS {PRESS * 1000:.1f} mm).")

        lowered = True
        if not node.run_path([pose_at(start, x0, y0, hover_z)], SPEED, "move above spiral start"):
            return
        if stop.requested:
            reason = "stopped by Ctrl+C"
            return
        source.start()                          # first window fills during the short pen-down move
        if not node.run_path([pose_at(start, x0, y0, paper_z)], SPEED, "pen down"):
            return

        log.info("Drawing. Ctrl+C to stop early.")
        t0 = time.monotonic()
        prev = (x0, y0)
        reason = "stopped by Ctrl+C"
        while not stop.requested:
            elapsed = time.monotonic() - t0
            if elapsed >= MAX_SECONDS:
                reason = f"time limit ({MAX_SECONDS:g} s)"
                break
            if source.finished():
                reason = "audio finished"
                break
            freq = source.reading()
            n = pitch_to_n(freq)
            pts = spiral.next_segment(n)
            if not pts:
                reason = f"spiral reached max radius ({MAX_RADIUS * 100:g} cm)"
                break
            travel = math.dist(prev, pts[0]) + sum(math.dist(a, b) for a, b in zip(pts, pts[1:]))
            if not node.run_path([pose_at(start, x, y, paper_z) for x, y in pts], SPIRAL_SPEED,
                                 f"segment {len(segs) + 1}"):
                reason = "segment failed (see error above)"
                break
            segs.append((node.last_plan_s, node.last_exec_s, travel))
            prev = pts[-1]
            heard = "silence" if freq is None else f"{freq:5.0f} Hz"
            heard += f"  level {source.level:.3f}"
            log.info(f"seg {len(segs):2d}  t={elapsed:5.1f} s  {heard}  "
                     f"n={'-' if n is None else f'{n:.2f}'}  {travel * 100:.1f} cm in {node.last_exec_s:.2f} s  "
                     f"(plan {node.last_plan_s * 1000:.0f} ms)")
    except KeyboardInterrupt:
        reason = "stopped immediately (Ctrl+C twice)"
    finally:
        source.close()
        if lowered:
            try:
                lift(node, start.position.z, log)
            except Exception as e:              # still report and shut down cleanly
                log.error(f"Pen lift failed: {e}. Lift the pen with the pendant.")
        if segs:
            plan = [s[0] for s in segs]
            exec_s = sum(s[1] for s in segs)
            travel = sum(s[2] for s in segs)
            log.info(f"Done: {reason}. {len(segs)} segments, {travel * 100:.0f} cm in {exec_s:.1f} s "
                     f"-> pen speed {travel / exec_s * 100:.1f} cm/s. Plan time avg "
                     f"{sum(plan) / len(plan) * 1000:.0f} ms, max {max(plan) * 1000:.0f} ms.")
        else:
            log.info(f"Done: {reason}. No segments drawn.")
        node.destroy_node()
        rclpy.shutdown()


def center_main():
    """Hover just above the spiral centre and check the whole circle is reachable."""
    check_pen_settings()
    rclpy.init()
    node = Drawer("spiral_center")
    log = node.get_logger()
    try:
        start = go_ready(node, log)
        if start is None:
            return
        cx, cy = spiral_center(start)
        if not node.run_path([pose_at(start, cx, cy, TABLE_Z + CENTER_HOVER)], SPEED, "move above centre"):
            return
        node.settle()

        # Reach check: plan (don't execute) the outer edge of the spiral at paper height.
        paper_z = TABLE_Z - PRESS
        rim = [pose_at(start, cx + MAX_RADIUS * math.cos(a), cy + MAX_RADIUS * math.sin(a), paper_z)
               for a in (2.0 * math.pi * k / 72 for k in range(73))]
        fraction = node.plan(rim).fraction
        if fraction >= 0.999:
            log.info(f"Reach check OK: the whole {MAX_RADIUS * 200:g} cm circle can be drawn.")
        else:
            log.warn(f"Reach check FAILED: only {fraction:.0%} of the outer edge can be planned. "
                     "Change CENTER_DX / CENTER_DY in draw_spiral_live.py.")
        log.info(f"Pen tip is {CENTER_HOVER * 1000:.0f} mm above the spiral centre ({cx:.3f}, {cy:.3f}). "
                 "Put the centre of the paper under it and tape the corners.")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
