from ur_moveit_py.audio_speed import draw_audio
from ur_moveit_py.draw_circle import circle_waypoints


def main():
    draw_audio("draw_circle_audio", circle_waypoints, "circle")


if __name__ == "__main__":
    main()
