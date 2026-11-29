# SO-101 Aimbot

An SO-101 arm plays Gridshot. Each frame goes through perception (find the screen, detect targets and the cursor), planning (mouse delta and click), then control.

## Setup

Requires [Pixi](https://pixi.prefix.dev/latest/)

```bash
pixi install
```

The frame source is `configs/camera.yaml`. Use `source: clip` with `clip_path` for a recording, `source: webcam` for a live camera, or `source: display` to capture a monitor. For display, `index` selects the monitor (`0` is the first, `1` the second).

Update `port` and `robot_id` in `configs/robot.yaml`

`configs/mouse.yaml` stores how many cursor pixels one inch of mouse travel
produces (`cursor_px_per_inch`). With CPI and in-game sensitivity fixed, that
is 800. The planner divides a cursor pixel error by that scale to get pad
millimetres. Game resolution and the perception warp size are not part of it.

To overwrite the scale from a measured move (pad millimetres, cursor pixels):

```bash
pixi run python scripts/run_calibration.py --mouse-mm 25.4 --cursor-px 800
```

## Run

```bash
pixi run main
```

## Components

Perception viewer. Shows the raw camera and a warped overlay of targets and the cursor. Press `q` to quit.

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

Arm / pad smoke test (dry-run by default). Short `move_polar`, oversize move with lift→home→continue, then `click`.

```bash
pixi run python scripts/run_arm_smoke.py
```

Set `port` and `dry_run: false` in `configs/robot.yaml` to talk to a real SO-101.

Tests:

```bash
pixi run test
pixi run -e dev pytest tests/perception
pixi run -e dev pytest tests/planning
pixi run -e dev pytest tests/control
```
