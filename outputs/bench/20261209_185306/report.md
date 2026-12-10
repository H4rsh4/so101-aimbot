# SO-101 Gridshot benchmark: 20261209_185306

![Dashboard](figures/dashboard.png)

## Headline

| Metric | Value |
|---|---|
| Run length | 30.0 s |
| Targets hit | 44 (0 aborted) |
| Hit rate | 1.47 hits/s (88 per minute) |
| Time per target | 663 ms mean, 596 ms median, 990 ms p90 |
| Hit on first move | 50% of targets |
| Corrections per target | 0.64 |
| Reaction latency (frame to arm moving) | 58 ms mean, 82 ms p90 |
| Camera / detection rate | 36 fps / 34 fps |
| Detection time per frame | 6.7 ms (p95 7.6 ms) |
| Arm speed on first moves | 102 mm/s over 22.4 mm average |
| Re-homes | 0 |

## Time budget per target

Each target's time is split into exclusive phases, so the rows add up to the average time per target.

| Phase | ms | Share |
|---|---|---|
| Waiting for fresh frame | 223 | 34% |
| Planning + IK | 2 | 0% |
| Arm moving | 306 | 46% |
| Arm settling | 76 | 11% |
| Clicking | 56 | 8% |
| Other | 2 | 0% |
| **Total** | **663** | 100% |

## Figures

**Time budget for every target**: one stacked bar per target; shows which targets were slow and why.

![Time budget](figures/time_budget.png)

**Arm**: move time against travel distance, and how much error the first move leaves behind.

![Arm](figures/arm.png)

**Latency**: reaction time from camera frame to arm motion, and detection cost per frame.

![Latency](figures/latency.png)
