# SO-101 Gridshot benchmark: 20261209_183841

![Dashboard](figures/dashboard.png)

## Headline

| Metric | Value |
|---|---|
| Run length | 30.0 s |
| Targets hit | 42 (0 aborted) |
| Hit rate | 1.40 hits/s (84 per minute) |
| Time per target | 708 ms mean, 740 ms median, 986 ms p90 |
| Hit on first move | 43% of targets |
| Corrections per target | 0.81 |
| Reaction latency (frame to arm moving) | 45 ms mean, 55 ms p90 |
| Camera / detection rate | 36 fps / 34 fps |
| Detection time per frame | 6.4 ms (p95 7.2 ms) |
| Arm speed on first moves | 105 mm/s over 23.1 mm average |
| Re-homes | 0 |

## Time budget per target

Each target's time is split into exclusive phases, so the rows add up to the average time per target.

| Phase | ms | Share |
|---|---|---|
| Waiting for fresh frame | 236 | 33% |
| Planning + IK | 1 | 0% |
| Arm moving | 330 | 47% |
| Arm settling | 82 | 12% |
| Clicking | 56 | 8% |
| Other | 2 | 0% |
| **Total** | **708** | 100% |

## Figures

**Time budget for every target**: one stacked bar per target; shows which targets were slow and why.

![Time budget](figures/time_budget.png)

**Arm**: move time against travel distance, and how much error the first move leaves behind.

![Arm](figures/arm.png)

**Latency**: reaction time from camera frame to arm motion, and detection cost per frame.

![Latency](figures/latency.png)
