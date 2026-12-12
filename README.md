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

Set `port` and `dry_run: false` in `configs/robot.yaml` to talk to a real SO-101.

## Benchmarks (no arm needed)

Measure where the time per target goes. Results print to the terminal and are
saved under `outputs/bench/`.

```bash
pixi run bench-perception            # perception stages on synthetic Gridshot frames
pixi run bench-motion                # predicted arm move times from a dry-run sweep
pixi run bench-budget                # combine both into time per target and a projected score
```

`bench-perception` times capture, detection, selection and planning, and on
synthetic frames scores detection against the known answer. For real numbers,
open Gridshot on the captured monitor and start a round during the countdown:

```bash
pixi run bench-perception --source display --scales 1 0.5 --save-frames 20
pixi run bench-perception --source frames --frames-dir outputs/bench/frames_<stamp>
```

`bench-motion` runs the real `MouseController` against a dry-run arm. The
streamed time (samples x `dt_s`) is a lower bound for the same move on the arm.
It also reports how far the mouse leaves the pad plane mid-slide and which pad
directions IK cannot reach. `--limits-scale 1 2 4` shows what raising the
limits in `configs/robot.yaml` would buy.

`bench-budget` tags each line as measured, config or assumed. Settle time and
gripper travel are assumptions (`--settle-s`, `--gripper-s`) until measured on
the arm. On the arm, `pixi run main` prints a `[stats]` line on exit with
average frame age, trajectory and settle time per move.

Results measured before the switch to the centre crosshair are kept in
[docs/benchmarks/baseline-0414167/](docs/benchmarks/baseline-0414167/README.md).

## Simulator (no arm needed)

`pixi run sim` plays a timed Gridshot game with the real pipeline, planner,
`MouseController` and `ArmController`. Only the servos, the mouse sensor, the
game and the screen are simulated (see `src/so101_aimbot/sim/world.py`). It
writes the same run folder as `gridshot-bench`, under `outputs/sim/`, plus
`game.json` with the game's own count of hits and misses.

```bash
pixi run sim --duration 30
pixi run sim --show                                            # live window; q stops early
pixi run sim --video                                           # save sim.mp4 in the run folder
pixi run sim --gain-scale-x 1.2 --note "x gain 20% high"       # inject a calibration error
pixi run sim --robot motion.synchronization=time               # override configs/robot.yaml
pixi run sim --perception respawn_wait_s=0                     # override configs/perception.yaml
pixi run sim --help                                            # every simulator setting
```

The viewer shows the robot's view (detections, chosen target, centre check,
hit and miss flashes), the mouse pad from above with the mouse's path (orange
where it lifted off), and the arm from the side with a zoomed mouse-height
gauge. Drawing slows the run by about 3%, so leave it off when comparing times.

Use it to compare strategies and to catch bugs before arm time, not to predict
the arm's score.

### The simulated arm on the real game

```bash
pixi run sim --game aimcrane            # one 30 s round of the real AimCrane Gridshot
pixi run sim --game aimcrane --video    # and record the viewer (no live window: it would take focus)
```

This opens https://aimcrane.com/aim-trainer in your installed Chrome, picks the
settings in `configs/aimcrane.yaml` (Gridshot, 30 s, Medium, Call of Duty at
sens 5: 0.033 deg per count, 80 deg FOV), finds the canvas on screen, and works
out the planner's scales from those settings, the canvas size and the
simulated mouse's resolution (`--mouse-cpi`, default 800), so nothing is
calibrated by hand and `configs/mouse.yaml` is left alone. It then takes
pointer lock with a real click and plays one round: the game, its hit judging,
the display and the screen capture are real; only the arm, servos and mouse
sensor are simulated, and the mouse's counts and clicks are sent as Windows
input. The official result is read off the page into `game.json`, with a
screenshot in `aimcrane_result.png`.

A run takes over your mouse and screen for about 45 s: keep your hands off,
and press Escape to end early. The virtual mouse only sends input while the
game holds pointer lock (the cursor is hidden) and switches itself off for good
the first time the cursor shows. Windows only. Capture time, target size, move lengths, click time and the
wait after a click are set from the team's logged runs; servo behaviour,
display latency and mouse lift-off distance are assumptions.

## Fitting the mouse gain

Each move logged by `gridshot-bench` (and `sim`) records the signed offset it
was asked to remove and the command it sent; the next offset seen for the
same target is what it left over. `fit-calibration` fits the gain from that:

```bash
pixi run fit-calibration outputs/bench/<run> [more runs...]
```

It prints the fitted `cursor_px_per_inch_x/y` next to the configured values,
how much each direction over- or undershoots, whether the gain changes with
move size, and the first-move hit rate the fitted gains should give. Runs
logged before these fields existed (2026-12-12) give no samples.

Tests:

```bash
pixi run test
pixi run -e dev pytest tests/perception
pixi run -e dev pytest tests/planning
pixi run -e dev pytest tests/control
```
