<div align="center">

# SO-101 Aimbot

**An SO-101 robot arm that plays the Gridshot aim trainer by moving and clicking a real mouse**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)](pyproject.toml)
[![Platform: Windows 11](https://img.shields.io/badge/platform-Windows%2011-lightgrey)](docs/usage.md)

[Video](docs/media/gridshot-round.mp4) · [Results](#results) · [Method](#method) · [Bench logs](https://github.com/H4rsh4/so101-aimbot/releases/tag/bench-logs-2026-12-16-18) · [Usage](docs/usage.md)

<img src="docs/media/gridshot-round.gif" width="720" alt="The arm playing a 30-second Gridshot round">

<sub>Round <code>20261218_124652</code> on a laptop screen: 6,202 points, 63 hits, 1 miss, 470 ms per hit. <a href="docs/media/gridshot-round.mp4">Full 34 s video</a>.</sub>

</div>

## Overview

[AimCrane](https://aimcrane.com/aim-trainer)'s Gridshot is a 30-second round
with three targets on screen at a time; each hit brings up a new one. Here an
SO-101 arm plays it with an ordinary USB mouse. It reads the game from a screen
capture, moves the mouse with inverse kinematics and jerk-limited joint
trajectories, and presses the button with a clicker jaw on its gripper. The
mouse's own counts close the loop: they decide when to click and how to
correct, and a small learned model compensates for slack in the arm's pan
joint.

Over 178 scored rounds the score went from 2,900 on the first to 6,700 on the
best. With the final settings the arm averaged 5,991 over 21 rounds with
0.4 misses per round. The best of four people playing by hand scored 6,622.

## Results

**Table 1.** AimCrane Gridshot, 30 s rounds, medium targets. Score = 100 × hits × accuracy.

| | Rounds | Score, mean (range) | Hits | Misses | ms per hit |
|---|---:|---:|---:|---:|---:|
| People playing by hand, best of 4 | 1 | 6,622 | 70 | 4 | 427 |
| Arm, first version (Dec 9) | 5 | 4,920 (4,600 – 5,100) | 46 – 51 | 0 | 584 – 646 |
| Arm, this version, final settings | 21 | 5,991 (5,202 – 6,500) | 53 – 65 | 0 – 2 | 458 – 564 |
| Arm, this version, best round | 1 | **6,700** | 67 | 0 | 435 |

The hand scores and the Dec 9 rounds are in `outputs/scores.csv`
([video of the Dec 9 version](https://github.com/user-attachments/assets/660e74f2-c655-4cd9-9b6b-d23495c479ea)).
The Dec 9 version ran on a different desk, monitor and laptop, so it is not a
controlled comparison. Everything from Dec 16 on uses one arm, desk and mouse.

<p align="center">
  <img src="docs/media/score-history.svg" width="100%" alt="Game score of every round, Dec 16 to 18">
</p>

<sub>**Figure 1.** Game score of every full round with a recorded result, in the order played, Dec 16–18 (178 rounds). The numbers along the top mark the changes in Table 2. Dotted lines: the game moved from a 2560×1440 monitor to a 1920×1080 one before round 45, and to the laptop's own screen at round 162. `scripts/plot_score_history.py` redraws it from the bench logs.</sub>

**Table 2.** Changes in the order they were made, with the rounds that first used them.

| # | Change | Rounds | Score |
|---:|---|---|---|
| 1 | First round with the real game | `20261216_201459` | 2,900 |
| 2 | Fixed allowance for sideways slack | `20261216_201847` | 3,400 |
| 3 | Slack modelled as a play operator, learned online | `20261218_003819` | 3,800 |
| 4 | Clicks and corrections decided on the mouse's own counts | `20261218_012513`, `012913`, `013819` | 4,700, 4,800, 4,600 |
| 5 | Faster short slides and settling | `20261218_020031`, `020116` | 5,200, 4,069 |
| 6 | Small neural net chooses each slide, alternated with the linear model | `20261218_100240` – `100613` | net 5,000 – 5,800, linear 4,000 – 4,400 |
| 7 | Net retrained on its own rounds; final settings | `20261218_114956` – `124652` (21 rounds) | 5,202 – 6,500 |

Every round's logs (moves, targets, frames, raw mouse counts, button events,
config and the game's own result page) are in the
[bench logs release](https://github.com/H4rsh4/so101-aimbot/releases/tag/bench-logs-2026-12-16-18).
`outputs/bench/runs_summary.csv` has one row of timing per round.

## Method

<p align="center">
  <img src="docs/media/system-loop.svg" width="100%" alt="Perception, planning, arm and mouse feedback loop">
</p>

<sub>**Figure 2.** The loop for each target. The forward path runs from the screen capture to the arm; the mouse's raw counts (blue) decide whether to click or correct before the next frame is read.</sub>

- **Perception.** Grab the game canvas, find the target spheres by colour, take
  the crosshair at the centre and pick the next target.
- **Planning.** Convert the pixel offset to millimetres of mouse travel from the
  game's field of view and sensitivity and the mouse's CPI. Solve inverse
  kinematics with Pinocchio, then stream a jerk-limited, phase-synchronised
  joint trajectory from Ruckig to the servos at 100 Hz.
- **Click.** A moving jaw on the gripper presses the mouse button. The gripper
  waits at a ready position and reopens as soon as the mouse reports the press.
- **Mouse feedback.** The arm's mouse is also read directly through Windows Raw
  Input. After the first move the pipeline clicks or corrects from those counts
  instead of waiting for a new frame, and takes up to three targets from one
  frame, since Gridshot's spheres do not move.
- **Mouse response model.** The pan joint loses 6–7 mm of travel when a
  sideways slide reverses. A small MLP ensemble predicts how far the mouse will
  really go from the slide sent and the two before it on that axis, and the
  controller inverts it to choose each slide. A linear model per move class,
  updated online with recursive least squares, is the fallback.

**Table 3.** Tools built for development. Details in [docs/usage.md](docs/usage.md).

| Tool | Command |
|---|---|
| Simulator: the real pipeline against simulated servos and the real game | `pixi run sim` |
| Trial recording: game screen and two cameras synced to the logs | `pixi run trial` |
| Lateral slack probe | `pixi run lateral-probe` |
| Click-timing bench | `pixi run click-bench` |
| Missed-click checker | `pixi run miss-check` |
| Response model fit, scored leave one round out | `pixi run fit-response` |

## Hardware

| Part | Details |
|---|---|
| Arm | SO-101 follower arm, driven through [LeRobot](https://github.com/huggingface/lerobot) |
| Clicker | Moving jaw that presses the mouse button: `assets/Moving_Jaw_SO101_Clicker.stl` |
| Mouse | SteelSeries USB mouse at 800 CPI on a mouse pad |
| Host | Windows 11, Chrome running [AimCrane](https://aimcrane.com/aim-trainer) |

## Getting started

Requires [Pixi](https://pixi.prefix.dev/latest/), and Windows for the live game.

```bash
pixi install
pixi run sim --duration 30          # no arm: simulated arm and game
pixi run play                       # the arm plays one AimCrane round
pixi run -e dev test                # tests
```

Set `port` in `configs/robot.yaml` first. [docs/usage.md](docs/usage.md)
covers calibration, recording trials and the measurement tools.

## Repository layout

```
src/so101_aimbot/
  perception/   capture, target and cursor detection
  planning/     pixels to mm, kinematics, Ruckig trajectories
  control/      arm and mouse control, raw mouse counts, slack and response models
  game/         AimCrane automation
  eval/         bench runner, logs, trial recording and review, probes, fits
  sim/          simulated servos, mouse, game and screen
configs/        robot, perception, game and model settings
scripts/        calibration, offline benchmarks, README figure
outputs/bench/  runs_summary.csv, one row per round
docs/           usage guide, figures, early baseline measurements (Dec 3–7)
```

## Limitations

- All results come from one arm, desk and mouse. The game screen changed twice
  during the Dec 18 rounds (Figure 1).
- The response models are fitted to this arm's logs and would need refitting
  for another arm (`pixi run fit-response`, with `--net` for the net).
- Live play needs Windows, for the Raw Input mouse counts.

## Contributors

Harsha Addagada, Joshua Cabebe, Natiq Ghafoor and Varun Mange. The first
version is at [heavydriver/so101-aimbot](https://github.com/heavydriver/so101-aimbot);
this repository keeps its history.

## Acknowledgements

[LeRobot](https://github.com/huggingface/lerobot) (SO-101 driver),
[Pinocchio](https://github.com/stack-of-tasks/pinocchio),
[Ruckig](https://github.com/pantor/ruckig) and
[AimCrane](https://aimcrane.com/aim-trainer). The SO-101 URDF in `assets/so101/` is
from [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100).

## License

MIT. See [LICENSE](LICENSE).
