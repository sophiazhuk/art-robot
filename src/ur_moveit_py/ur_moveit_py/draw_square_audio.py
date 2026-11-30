from ur_moveit_py.audio_speed import draw_audio
from ur_moveit_py.draw_square import square_waypoints


def main():
    draw_audio("draw_square_audio", square_waypoints, "square")


if __name__ == "__main__":
    main()
