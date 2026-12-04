# art-robot

## Set Up Guide
 
### Run the sim over SSH Windows
 
First time only, on the lab machine:
```bash
source set_pixi_env
cd /local/$USER
git clone git@github.com:sophiazhuk/art-robot.git
cd art-robot
pixi install
```
 
Every session:
 
1. Start VcXsrv (PowerShell):
```powershell
& "C:\Program Files\VcXsrv\vcxsrv.exe" :0 -multiwindow -clipboard -ac
```
2. Open terminal 1 and terminal 2 (PowerShell). In each:
```powershell
$env:DISPLAY = "127.0.0.1:0.0"
ssh -Y -J <user>@jump.cs.wwu.edu <user>@kb311-10.cs.wwu.edu
```
3. In both terminals:
```bash
source set_pixi_env
cd /local/$USER/art-robot
```
4. Terminal 1:
```bash
pixi run sim
```
5. Wait for RViz and Gazebo to open with the arm standing up.
6. Terminal 2:
```bash
pixi run square
```
7. Stop with `Ctrl+C` in each terminal.
On macOS, install XQuartz, skip steps 1 and the `$env:DISPLAY` line, and use the same `ssh -Y` command.

### See the pen in RViz

`square`, `circle` and `measure_pose` attach the pen to the arm in MoveIt, so it shows in RViz as a cylinder on the end of the arm (not in Gazebo). The cylinder stops 1 cm short of the real tip so that MoveIt lets the tip touch the table; a red sphere marks the exact tip. The sphere needs a one-time RViz setup:

1. In RViz, click **Add**, choose **By display type → rviz_default_plugins → Marker**, then **OK**.
2. Expand the new **Marker** display, double-click the empty value next to **Topic**, type `/visualization_marker` and press Enter.
3. **File → Save Config** so it's there next time.

The display shows an error or warning until one of those commands is running; after that the sphere stays on the arm. Pen size is set by `PEN_LENGTH`, `PEN_RADIUS` and `PEN_CLEARANCE` in `src/ur_moveit_py/ur_moveit_py/drawing.py`.

### Pen pressure

Shapes lower the pen to `TABLE_Z`, draw, then lift. `PRESS_MM` sets how far below the table surface the tip is pushed (default 0). The holder is rigid, so change it in 0.5 mm steps; anything above 3 mm is refused.
```bash
PRESS_MM=-5 pixi run square    # dry run, 5 mm above the paper
PRESS_MM=0.5 pixi run square
```

### Preview the live spiral (no ROS)

Writes a real-size SVG of what the arm would draw for a pitch source. Spiral settings are at the top of `src/ur_moveit_py/ur_moveit_py/spiral.py`.
```bash
pixi run python test_spiral.py steps       # low/high alternating
pixi run python test_spiral.py sweep       # 100 -> 2000 Hz glide
pixi run python test_spiral.py clip.wav    # a song clip, 16-bit .wav
```

### Live spiral (sim or arm)

With sim (or driver + moveit) running, in a second terminal:
```bash
pixi run spiral-center                      # pen hovers over the spiral centre; put the paper's centre under it
AUDIO=mozart.wav pixi run spiral-live       # .wav path relative to the repo folder (16-bit PCM)
AUDIO=sweep pixi run spiral-live            # no file needed
```
`Ctrl+C` once stops after the current segment and lifts the pen. Twice stops immediately.

#### From the microphone

Run these on the computer the mic is plugged into (the one running `spiral-live`).
```bash
pixi run python -m sounddevice              # list audio devices; note the mic's number or name
MIC=2 pixi run mic-test                     # 10 s of readings: play music, check level and Hz change
MIC=2 PRESS_MM=<value> pixi run spiral-live # draw live from the mic (AUDIO=mic is the default)
```
- No `MIC` = system default input.
- If `mic-test` shows `silence` while music plays, move the mic closer to the speaker or add `MIC_SILENCE=0.005`.
- Put the mic next to the speaker and away from the arm, so it hears the music rather than the motors.

### Run on the arm in the robot lab
  
1. Log into the lab computer connected to the arm. Open three terminals. In each:
```bash
source set_pixi_env
cd /local/$USER/art-robot
git pull
```
2. Test in sim first. Terminal 1: `pixi run sim`. Terminal 2: `pixi run square`. Then `Ctrl+C` both.
3. Turn on the arm and set the teach pendant to remote control mode.
4. Clear the table and the area around the arm.
5. Terminal 1:
```bash
pixi run driver
```
6. Terminal 2:
```bash
pixi run moveit
```
7. Check that RViz shows the arm in its real pose.
8. Terminal 3, with a hand near the e-stop:
```bash
pixi run square
```
9. Stop with `Ctrl+C` in terminals 3, 2, then 1.

 ## Project Summary

Music Frequency Art Bot for CSCI 497F (Robotics). A UR3e robot arm that turns sound into drawings. We analyze the audio's frequencies and convert them into patterns the arm draws with a marker.

Group 6: Daisy N, Meadow C, Sophia Z, Haakon S

 ## References
 
- [Lab equipment info: UR3e arm](https://github.com/MRRP-lab/equipment-info/tree/main/robotarm)
- [Universal Robots ROS 2 driver docs](https://docs.universal-robots.com/Universal_Robots_ROS2_Documentation/)
- [MoveIt 2 docs](https://moveit.picknik.ai/main/index.html)
- [ROS 2 Jazzy launch file tutorial](https://docs.ros.org/en/jazzy/Tutorials/Intermediate/Launch/Launch-Main.html)
- [ROS 2 executors and threading](https://docs.ros.org/en/jazzy/Concepts/Intermediate/AboutExecutors.html)
