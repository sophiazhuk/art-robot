"""Listen, then draw the song's FFT spectrum as a 6-fold spoke mandala, with the LEDs running.
    pixi run mandala-audio                               # listen to the mic
    pixi run python -m ur_moveit_py.draw_fft_mandala song.wav --preview   # picture only

Listens for MANDALA_SECONDS, turns the averaged spectrum into spokes
(audio_shapes.py: loud pitch = long spoke), saves fft_mandala_preview.png, then
draws it. The speed comes from audio_speed.py
"""
import os
import sys

from ur_moveit_py.drawing import draw
from ur_moveit_py.audio_shapes import fft_mandala_strokes, get_audio, preview, strokes_to_waypoints
from ur_moveit_py.audio_speed import record, speed_from_audio
from ur_moveit_py.led_strip import LightShow

MANDALA_SECONDS = 8.0   # listening time


def draw_audio_mandala(node_name: str = "draw_fft_mandala"):
    show = LightShow()                                  # LED: lights on
    show.start()
    heard = {}                                          # carries the spokes from listen() to the shape

    def listen(log):                                    # drawing.draw() calls  first
        audio, sample_rate = record(log, show, MANDALA_SECONDS)
        strokes, info = fft_mandala_strokes(audio, sample_rate)
        for line in info:
            log.info(line)
        try:
            preview(strokes, "fft_mandala_preview.png", "FFT spoke mandala")
        except Exception:                               # no matplotlib: skip the picture
            pass
        heard["strokes"] = strokes
        return speed_from_audio(audio, sample_rate, log)

    try:
        draw(node_name, lambda start: strokes_to_waypoints(start, heard["strokes"]),
             "mandala", speed=listen)
    finally:
        show.stop()                                     # LED: lights off


def main():
    wavs = [a for a in sys.argv[1:] if a.lower().endswith(".wav")]
    if wavs:
        os.environ["AUDIO_SOURCE"] = wavs[0]           # play this song instead of the mic

    if "--preview" in sys.argv:                        # picture only, no robot, no LEDs
        audio, sr, _ = get_audio(MANDALA_SECONDS)
        strokes, info = fft_mandala_strokes(audio, sr)
        print("\n".join(info))
        preview(strokes, "fft_mandala_preview.png", "FFT spoke mandala")
        return

    draw_audio_mandala("draw_fft_mandala")


if __name__ == "__main__":
    main()
