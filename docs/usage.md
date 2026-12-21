# Usage

## Setup

Requires [Pixi](https://pixi.prefix.dev/latest/).

```bash
pixi install
```

Set `port` in `configs/robot.yaml` (`pixi run lerobot-find-port` finds it).
LeRobot reads the arm's calibration from `configs/so101.json`
(`calibration_dir` and `robot_id` in `configs/robot.yaml`). To calibrate another
arm:

```bash
pixi run lerobot-calibrate --robot.type=so101_follower --robot.port=<PORT> --robot.id=<ROBOT_ID> --robot.calibration_dir=configs
```

## Play AimCrane with the arm

```bash
pixi run play                       # home, Enter, then one round of AimCrane Gridshot
pixi run play --mouse-cpi 800       # CPI of the mouse the arm holds (default 800)
pixi run play --sensitivity 4       # game sensitivity for this round
pixi run play --no-counts           # screen-only: do not read the arm's mouse
pixi run play --robot count_feedback.verify_radius_ratio=0.7   # override a config key
```

This homes the arm, waits for Enter, opens AimCrane in Chrome with the settings
in `configs/aimcrane.yaml`, finds the game canvas on whichever monitor Chrome
opened on and captures only that canvas. The planner's scales come from the
game settings, the canvas width and `--mouse-cpi`. It presses Start, clicks the
canvas for pointer lock and plays until the round ends. Escape or `q` stops the
arm. The run folder under `outputs/bench/` holds the logs plus `game.json` and
`aimcrane_result.png` with the official result.

The arm's mouse is read through Windows Raw Input (`count_feedback.device` in
`configs/robot.yaml`). List the mice Windows sees with:

```bash
pixi run python -m so101_aimbot.control.raw_mouse
```

## Record a trial for video review

```bash
pixi run trial-check                # no arm: list cameras, record 5 s of each stream, save stills
pixi run trial                      # pixi run play, recording the game screen and both cameras
pixi run trial --smooth             # slower motion and less sideways overshoot, one round
pixi run trial-review [run]         # re-cut the review (default: the newest recorded run)
```

`pixi run trial` records the primary monitor (GPU capture, 60 fps) and the
cameras in `configs/recording.yaml` (a phone at pad level; a C920 overhead is set up but off)
into `outputs/bench/<run>/video/`, which is not committed. Every frame carries
the wall clock at which it arrived and `meta.json` stores the wall clock of the
logs' `t_s = 0`, so frames line up with `moves.csv` and `targets.csv`. The
review measures each stream's delay from the arm's logged motion and writes
`video/review/index.html`: the whole round with the cameras under the game, and
a slow clip and a sheet of key frames for every target that needed corrections
or was aborted.

`pixi run trial-replay <run> [...]` replays a trial's target offsets through
the planner and a dry-run arm to compare settings offline.

## Measurement tools

```bash
pixi run lateral-probe              # plan the 24-slide sideways probe (no motion)
pixi run lateral-probe --live       # run it on the arm against a local target page
pixi run lateral-review outputs/lateral_probe/<run>
pixi run click-bench --live         # gripper press/release points and click timing
pixi run miss-check outputs/bench/<run>
pixi run fit-calibration outputs/bench/<run> [...]
pixi run fit-response --all --out configs/response_model_new.json
pixi run fit-response --all --net configs/response_net_new.npz
```

- `lateral-probe` moves +20 mm, -20 mm and home in 4 mm steps, then in 20 mm
  steps, recording commanded and measured joint angles, the browser's raw mouse
  deltas and the overhead camera. `--read-pose` reads the arm without moving
  it. `lateral-review` tracks landmarks on the arm in the overhead video.
- `click-bench` clicks only into a local page that has taken pointer lock.
- `miss-check` flags clicks whose sphere is still under the press point in the
  frames after it, using the arm mouse's counts.
- `fit-calibration` fits the cursor gain from signed moves.
- `fit-response` fits the per-class response lines (and with `--net` trains the
  travel net) from rounds logged with mouse counts, scored leave one round out.

## Simulator (no arm needed)

```bash
pixi run sim --duration 30
pixi run sim --show                                    # live window; q stops early
pixi run sim --video                                   # save sim.mp4 in the run folder
pixi run sim --robot motion.synchronization=time       # override configs/robot.yaml
pixi run sim --game aimcrane                           # simulated arm on the real AimCrane page
pixi run sim --help                                    # every simulator setting
```

`pixi run sim` plays a timed Gridshot game with the real pipeline, planner,
`MouseController` and `ArmController`. Only the servos, the mouse sensor, the
game and the screen are simulated (`src/so101_aimbot/sim/world.py`). With
`--game aimcrane` the game, its hit judging and the screen capture are real and
the simulated mouse's counts and clicks are sent as Windows input; it takes
over the mouse and screen for about 45 s. Use the simulator to compare
strategies and catch bugs before arm time, not to predict the arm's score.

## Offline benchmarks

```bash
pixi run bench-perception            # perception stages on synthetic Gridshot frames
pixi run bench-motion                # predicted arm move times from a dry-run sweep
pixi run bench-budget                # time per target and a projected score
pixi run bench-report outputs/bench/<run>   # summary and figures for a logged round
```

Results measured before the switch to the centre crosshair are in
[benchmarks/baseline-0414167/](benchmarks/baseline-0414167/README.md).

The README's score figure is redrawn from the
[bench logs release](https://github.com/H4rsh4/so101-aimbot/releases/tag/bench-logs-2026-12-16-18)
unzipped into `outputs/`:

```bash
pixi run -e dev python scripts/plot_score_history.py
```

## Components

```bash
pixi run main                                          # the original entry point
pixi run perception                                    # perception viewer; q quits
pixi run python scripts/run_calibration.py --teach-home
pixi run python scripts/run_gripper_calibration.py
pixi run python scripts/run_arm_smoke.py               # dry run unless dry_run: false
```

## Tests

```bash
pixi run -e dev test
```
