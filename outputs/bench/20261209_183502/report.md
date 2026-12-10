# SO-101 Gridshot benchmark: 20261209_183502

![Dashboard](figures/dashboard.png)

## Headline

| Metric | Value |
|---|---|
| Run length | 30.0 s |
| Targets hit | 43 (2 aborted) |
| Hit rate | 1.43 hits/s (86 per minute) |
| Time per target | 640 ms mean, 517 ms median, 983 ms p90 |
| Hit on first move | 52% of targets |
| Corrections per target | 0.67 |
| Reaction latency (frame to arm moving) | 67 ms mean, 83 ms p90 |
| Camera / detection rate | 38 fps / 36 fps |
| Detection time per frame | 6.2 ms (p95 7.2 ms) |
| Arm speed on first moves | 108 mm/s over 23.7 mm average |
| Re-homes | 0 |

## Time budget per target

Each target's time is split into exclusive phases, so the rows add up to the average time per target.

| Phase | ms | Share |
|---|---|---|
| Waiting for fresh frame | 218 | 34% |
| Planning + IK | 1 | 0% |
| Arm moving | 296 | 46% |
| Arm settling | 71 | 11% |
| Clicking | 53 | 8% |
| Other | 2 | 0% |
| **Total** | **640** | 100% |

## Figures

**Time budget for every target**: one stacked bar per target; shows which targets were slow and why.

![Time budget](figures/time_budget.png)

**Arm**: move time against travel distance, and how much error the first move leaves behind.

![Arm](figures/arm.png)

**Latency**: reaction time from camera frame to arm motion, and detection cost per frame.

![Latency](figures/latency.png)
