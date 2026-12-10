# SO-101 Gridshot benchmark: 20261209_185119

![Dashboard](figures/dashboard.png)

## Headline

| Metric | Value |
|---|---|
| Run length | 30.0 s |
| Targets hit | 43 (0 aborted) |
| Hit rate | 1.43 hits/s (86 per minute) |
| Time per target | 680 ms mean, 742 ms median, 975 ms p90 |
| Hit on first move | 49% of targets |
| Corrections per target | 0.67 |
| Reaction latency (frame to arm moving) | 64 ms mean, 83 ms p90 |
| Camera / detection rate | 36 fps / 34 fps |
| Detection time per frame | 6.6 ms (p95 7.6 ms) |
| Arm speed on first moves | 101 mm/s over 21.9 mm average |
| Re-homes | 0 |

## Time budget per target

Each target's time is split into exclusive phases, so the rows add up to the average time per target.

| Phase | ms | Share |
|---|---|---|
| Waiting for fresh frame | 239 | 35% |
| Planning + IK | 1 | 0% |
| Arm moving | 308 | 45% |
| Arm settling | 74 | 11% |
| Clicking | 56 | 8% |
| Other | 2 | 0% |
| **Total** | **680** | 100% |

## Figures

**Time budget for every target**: one stacked bar per target; shows which targets were slow and why.

![Time budget](figures/time_budget.png)

**Arm**: move time against travel distance, and how much error the first move leaves behind.

![Arm](figures/arm.png)

**Latency**: reaction time from camera frame to arm motion, and detection cost per frame.

![Latency](figures/latency.png)
