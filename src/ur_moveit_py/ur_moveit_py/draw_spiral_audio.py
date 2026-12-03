"""Listens for SPIRAL_SECONDS and cuts the recording into one slice per spiral
segment.
low notes = long shallow waves, high notes = short deep waves. 
speed comes from audio_speed.py
"""
import copy

import numpy as np

from ur_moveit_py.drawing import draw
from ur_moveit_py.audio_analysis import dominant_frequency, pitch_to_n
from ur_moveit_py.audio_speed import FREQ_HI, FREQ_LO, record, speed_from_audio
from ur_moveit_py.led_strip import LightShow
from ur_moveit_py.spiral import START_RADIUS, Spiral

SPIRAL_SECONDS = 15.0   # listen this long; one slice per spiral segment
SPIRAL_POINT_EVERY = 2  # keep every 2nd spiral point (1 mm apart) 


def spiral_segment_count() -> int:
    """# of next_segment() calls a full spiral takes """
    dry, count = Spiral(), 0
    while dry.next_segment(0.5):
        count += 1
    return count


def notes_per_segment(audio, sample_rate, log) -> list:
    """Split the recording into one slice per spiral segment; each slice's note
    (0..1, or None for silence)."""
    slices = np.array_split(audio, spiral_segment_count())
    notes = [pitch_to_n(dominant_frequency(s, sample_rate, FREQ_LO, FREQ_HI), FREQ_LO, FREQ_HI)
             for s in slices]
    heard = [n for n in notes if n is not None]
    log.info(f"Spiral: {len(notes)} segments, {len(heard)} with a note"
             + (f", notes {min(heard):.2f}..{max(heard):.2f}" if heard else " (all silent)"))
    return notes


def spiral_waypoints(start, notes):
    """The whole spiral as pen-tip poses at paper height. The spiral starts right
    where the pen goes down (`start`) and winds out around a center just -x of it."""
    sp = Spiral(cx=start.position.x - START_RADIUS, cy=start.position.y)
    points = [sp.start_point()]
    for n in notes:
        segment = sp.next_segment(n)
        if not segment:
            break
        points += segment
    points = points[::SPIRAL_POINT_EVERY] + [points[-1]]
    waypoints = []
    for x, y in points:
        p = copy.deepcopy(start)
        p.position.x, p.position.y = x, y
        waypoints.append(p)
    return waypoints


def draw_audio_spiral(node_name: str = "draw_spiral_audio"):
    show = LightShow()                                  # LED: lights on
    show.start()
    heard = {}                                       

    def listen(log):                                    # drawing.draw()
        audio, sample_rate = record(log, show, SPIRAL_SECONDS)
        heard["notes"] = notes_per_segment(audio, sample_rate, log)
        return speed_from_audio(audio, sample_rate, log)

    try:
        draw(node_name, lambda start: spiral_waypoints(start, heard["notes"]), "spiral",
             speed=listen)
    finally:
        show.stop()                                     # LED: lights off


def main():
    draw_audio_spiral("draw_spiral_audio")


if __name__ == "__main__":
    main()
