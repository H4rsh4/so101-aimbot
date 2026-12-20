# SO-101 Aimbot

An SO-101 robot arm plays the Gridshot aim trainer by moving and clicking a
real mouse. It reads the game from a screen capture, moves the mouse with
inverse kinematics and jerk-limited joint trajectories, presses the button
with its gripper, and checks where the mouse went from the mouse's own sensor.

![The arm playing a Gridshot round](docs/media/gridshot-round.gif)

Round `20261218_124652`, game on a laptop screen: 6,200 points, 63 hits,
1 miss, 470 ms per hit. [Full 34 s video](docs/media/gridshot-round.mp4).

## Results

AimCrane Gridshot, 30 s rounds, medium targets. Score = 100 × hits × accuracy.

| | Score |
|---|---|
| First version, Dec 9 (5 rounds, `outputs/scores.csv`, [video](https://github.com/user-attachments/assets/660e74f2-c655-4cd9-9b6b-d23495c479ea)) | 4,600 – 5,100, no misses |
| People playing by hand (best of 4) | 6,622 |
| This version, best round (`20261218_110558`) | **6,700**, 67 hits, no misses |
| This version, all 21 rounds with the final settings | 5,202 – 6,500, mean 5,990 |

The Dec 9 version ran on a different desk, monitor and laptop, so the first and
last rows are not a controlled comparison. The rows below are all on one arm and
desk, in the order the changes were made. Every round's logs are in the
[bench logs release](https://github.com/H4rsh4/so101-aimbot/releases/tag/bench-logs-2026-12-16-18); `outputs/bench/runs_summary.csv` has one row per round.

| Change | Rounds | Score |
|---|---|---|
| First round with the real game | `20261216_201459` | 2,900 |
| Fixed allowance for sideways slack | `20261216_201847` | 3,400 |
| Slack modelled as a play operator, learned online | `20261218_003819` | 3,800 |
| Clicks and corrections decided on the mouse's own counts | `20261218_012513`, `012913`, `013819` | 4,700, 4,800, 4,600 |
| Faster short slides and settling | `20261218_020031`, `020116` | 5,200, 4,069 |
| Small neural net chooses each slide, vs. linear model | `20261218_100240` – `100613` | 5,000 – 5,800 vs 4,000 – 4,400 |
| Net retrained on its own rounds, final settings | `20261218_114956` – `124652` (21 rounds) | 5,202 – 6,500 |

From `20261218_090255` the game ran on a 1920×1080 monitor instead of
2560×1440, and from `20261218_122909` on the laptop's own screen.

## How it works

![Perception, planning and control loop](docs/media/system-loop.png)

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

Tools built along the way: a simulator that runs the real pipeline against
simulated servos and the real game (`pixi run sim`), trial recording with the
game screen and two cameras synced to the logs (`pixi run trial`), a lateral
slack probe, a click-timing bench and a missed-click checker. See
[docs/usage.md](docs/usage.md).

## Hardware

- SO-101 follower arm, driven through [LeRobot](https://github.com/huggingface/lerobot)
- Clicker jaw that presses the mouse button: `assets/Moving_Jaw_SO101_Clicker.stl`
- SteelSeries USB mouse at 800 CPI on a mouse pad
- Windows 11 with Chrome running [AimCrane](https://aimcrane.com/aim-trainer)

## Run

Requires [Pixi](https://pixi.prefix.dev/latest/) and Windows for the live game.

```bash
pixi install
pixi run sim --duration 30          # no arm: simulated arm and game
pixi run play                       # the arm plays one AimCrane round
pixi run -e dev test                # tests
```

Set `port` in `configs/robot.yaml` first. [docs/usage.md](docs/usage.md)
covers calibration, recording trials and the measurement tools.

## Layout

```
src/so101_aimbot/
  perception/   capture, target and cursor detection
  planning/     pixels to mm, kinematics, Ruckig trajectories
  control/      arm and mouse control, raw mouse counts, slack and response models
  game/         AimCrane automation
  eval/         bench runner, logs, trial recording and review, probes, fits
  sim/          simulated servos, mouse, game and screen
configs/        robot, perception, game and model settings
outputs/bench/  runs_summary.csv, one row per round
project-docs/   reports and slides on the first version
```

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
