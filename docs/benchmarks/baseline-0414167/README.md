# Baseline: crosshair search (before the centre-crosshair change)

Benchmarks measured on commit `0414167` ("small fixes"), plus the uncommitted
bench scripts and pipeline timing in `local-changes-at-baseline.patch`. On this
code the crosshair is found by searching every frame with `detect_cursor`.

the `speed-up` branch of heavydriver/so101-aimbot (PR #2, merged into its `main` on 2026-12-03)
replaced that search with `cursor_mode: center`. That mode takes the crosshair
to be the frame centre, and `center_on_target` checks whether that spot is
purple. These files are kept so the change can be justified with numbers.
They are copies: the bench scripts overwrite `outputs/bench/*_summary.json` on
every run.

## Why the crosshair search was replaced

**1. The crosshair search took most of the perception time.**
The perception bench ran on live display capture: 2560×1600, 150 frames, 133 of
them Gridshot frames, OpenCV 5.0.0, perspective warp off. The run is
`perception_20261203_152323.csv`; its summary is `perception_summary.json`.

| Stage (full resolution) | p50 ms | p95 ms |
|---|---|---|
| capture | 37.2 | 49.1 |
| detect_targets | 46.8 | 52.8 |
| **detect_cursor** | **211.3** | **279.4** |
| select + plan | 0.8 | 1.2 |
| **total** | **295.5** | **373.1** |

`detect_cursor` takes about 70% of each perception pass: a mean of 195 ms out
of 276 ms. In the time budget (`budget.json`) perception costs 516 ms of the
2385 ms per target, against a goal of 588 ms per target.

**2. Running the search faster made it wrong.**
At half resolution, `detect_cursor` falls to 48 ms (p50) and the whole pass to
100 ms. But its median error against the full-resolution answer is **2102 px**,
because it locks onto another "+" on the screen. Target detection at half
resolution is still usable: recall 1.0, 2.3 px median error, 0.52 extra targets
per frame. That is why `budget.json` lists "+ faster crosshair search" as a
target, not a result.

**3. The crosshair never moves, so the search kept re-finding a fixed point.**
`results/crosshair_vs_center.json` comes from a check run on 2026-12-07,
before the pull. It ran the baseline `detect_cursor` over the 60 frames saved in
`outputs/bench/frames_*` (not committed).

| Run | Frames that show the game | Crosshair offset from screen centre |
|---|---|---|
| `frames_20261203_152323` | 20 of 20 | (−10, +89) px in every frame |
| `frames_20261203_152223` | 0000–0003 | (−10, +26) px in every frame |

In Gridshot the view turns under a crosshair that stays at the centre of the
game canvas. The two runs differ only because the browser page was scrolled
differently. So the full-resolution search spent about 200 ms per frame to find
a position that is constant for the whole run.

## Caveats for the comparison

- **The centre method only works when the capture is centred on the game.**
  `center_cursor` returns the frame centre plus `cursor_offset_x/y`, which are
  `0, 0` in the new config. That is correct for a fullscreen game. These
  baseline recordings were made in a windowed browser. To replay them through
  the new method, set the offset to `(-10, 89)` for run 152323, or record new
  frames with the game fullscreen.
- **"Found 100%, 0 px error" at full resolution is not a measured accuracy.**
  The bench scores each scale against the full-resolution answer. Without a
  ground truth, full resolution is scored against itself.
- **Some frames counted as gameplay are not.** `_scene_is_game` only checks
  how dark the frame is. In run 152223, 9 frames return (+1084, +764), which is
  the taskbar volume icon; frame 0005, checked by eye, shows the VS Code window.
  Frame 0016 is the results screen. Leave these frames out of any crosshair
  comparison.
- **`latency_display.json` is not a valid result.** All 30 trials missed the
  stimulus (0 hits), so it is kept only as a record.

## Files

| File | What it is |
|---|---|
| `results/perception_summary.json` | Per-stage timing and quality at 1.0× and 0.5× (run 152323) |
| `results/perception_20261203_152323.csv` | Per-frame rows behind that summary |
| `results/perception_20261203_152044.csv` | Display run where no frame showed the game |
| `results/perception_20261203_151400.csv` | Earlier run at 1.0×, 0.75× and 0.5×, all frames counted as game frames |
| `results/motion_summary.json`, `motion_*.csv` | Dry-run arm move times (`bench-motion`) |
| `results/budget.json` | Time per target and scenarios (`bench-budget`) |
| `results/capture_cost.json` | Capture cost for display and webcam drain settings (2026-12-07) |
| `results/latency_display*.{json,csv}` | Failed latency run, see caveats |
| `results/crosshair_vs_center.json` | Baseline crosshair position per saved frame (see point 3 above) |
| `perception.yaml`, `mouse.yaml` | Configs at `0414167`: full-resolution detection, `cursor_score_min: 11000`, HSV lower `[128, 40, 70]`, 170/210 cursor px per inch |
| `local-changes-at-baseline.patch` | Uncommitted pipeline, `main.py`, README and test edits the benches ran with |
