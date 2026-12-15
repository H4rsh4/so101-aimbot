# SO-101 Aimbot

An SO-101 robot arm plays [Gridshot](https://aimcrane.com/aim-trainer) by physically moving and clicking a real mouse. A camera or screen capture watches the game, and the arm moves the mouse to hit targets.

https://github.com/user-attachments/assets/660e74f2-c655-4cd9-9b6b-d23495c479ea

## Method

1. **Perception**: grab a frame, find the game screen, then detect the targets and the cursor. Pick the target nearest the cursor.
2. **Planning**: convert the target-to-cursor offset from pixels to millimetres of mouse travel, then solve inverse kinematics and build a smooth joint trajectory with [Ruckig](https://github.com/pantor/ruckig)
3. **Control**: move the arm, take a fresh frame to correct any error, then click with the gripper

Perception and control run on separate threads so a new frame is always ready as soon as the arm stops

## Setup

Requires [Python](https://www.python.org/downloads) and [Pixi](https://pixi.prefix.dev/latest). From the project root:

```bash
pixi install
```

1. **Frame source**: in `configs/camera.yaml`, set `source` to `clip` (a recording, with `clip_path`), `webcam`, or `display` (`index` picks the monitor).
2. **Robot**: set `port` and `robot_id` in `configs/robot.yaml`, then calibrate:
   ```bash
   pixi run lerobot-find-port
   pixi run lerobot-calibrate --robot.type=so101_follower --robot.port=<PORT> --robot.id=<ROBOT_ID>
   ```
3. **Teach home**: place the arm so the gripper holds the mouse at its rest spot on the pad, then save that pose as home:
   ```bash
   pixi run python scripts/run_calibration.py --teach-home
   ```
4. **Mouse calibration**: set `cursor_px_per_inch` in `configs/mouse.yaml` (cursor pixels per inch of mouse travel).

## Run

```bash
pixi run main
```

## Components

Perception viewer. Shows the raw frame and an overlay of targets and the cursor. Press `q` to quit:

```bash
pixi run perception
```

Robot calibration - teach home from the current pose, or set max radius:

```bash
pixi run python scripts/run_calibration.py --teach-home
pixi run python scripts/run_calibration.py --max-radius-mm 40
```

Gripper open / closed calibration. Disables gripper torque so you can move it by hand, then writes `gripper.open` / `gripper.closed` into `configs/robot.yaml`:

```bash
pixi run python scripts/run_gripper_calibration.py
pixi run python scripts/run_gripper_calibration.py --test-click
pixi run python scripts/run_gripper_calibration.py --open 70 --closed 5
```

Arm test:

```bash
pixi run python scripts/run_arm_smoke.py
```
