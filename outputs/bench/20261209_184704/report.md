# SO-101 Gridshot benchmark: 20261209_184704

![Dashboard](figures/dashboard.png)

## Headline

| Metric | Value |
|---|---|
| Run length | 30.0 s |
| Targets hit | 42 (1 aborted) |
| Hit rate | 1.40 hits/s (84 per minute) |
| Time per target | 685 ms mean, 733 ms median, 974 ms p90 |
| Hit on first move | 45% of targets |
| Corrections per target | 0.70 |
| Reaction latency (frame to arm moving) | 68 ms mean, 82 ms p90 |
| Camera / detection rate | 36 fps / 34 fps |
| Detection time per frame | 6.9 ms (p95 7.7 ms) |
| Arm speed on first moves | 108 mm/s over 23.2 mm average |
| Re-homes | 0 |

## Time budget per target

Each target's time is split into exclusive phases, so the rows add up to the average time per target.

| Phase | ms | Share |
|---|---|---|
| Waiting for fresh frame | 241 | 35% |
| Planning + IK | 1 | 0% |
| Arm moving | 304 | 44% |
| Arm settling | 79 | 12% |
| Clicking | 56 | 8% |
| Other | 2 | 0% |
| **Total** | **685** | 100% |

## Figures

**Time budget for every target**: one stacked bar per target; shows which targets were slow and why.

![Time budget](figures/time_budget.png)

**Arm**: move time against travel distance, and how much error the first move leaves behind.

![Arm](figures/arm.png)

**Latency**: reaction time from camera frame to arm motion, and detection cost per frame.

![Latency](figures/latency.png)
