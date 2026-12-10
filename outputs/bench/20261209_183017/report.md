# SO-101 Gridshot benchmark: 20261209_183017

![Dashboard](figures/dashboard.png)

## Headline

| Metric | Value |
|---|---|
| Run length | 30.0 s |
| Targets hit | 40 (1 aborted) |
| Hit rate | 1.33 hits/s (80 per minute) |
| Time per target | 717 ms mean, 743 ms median, 1063 ms p90 |
| Hit on first move | 45% of targets |
| Corrections per target | 0.78 |
| Reaction latency (frame to arm moving) | 69 ms mean, 83 ms p90 |
| Camera / detection rate | 36 fps / 34 fps |
| Detection time per frame | 6.5 ms (p95 7.5 ms) |
| Arm speed on first moves | 107 mm/s over 23.1 mm average |
| Re-homes | 0 |

## Time budget per target

Each target's time is split into exclusive phases, so the rows add up to the average time per target.

| Phase | ms | Share |
|---|---|---|
| Waiting for fresh frame | 260 | 36% |
| Planning + IK | 2 | 0% |
| Arm moving | 313 | 44% |
| Arm settling | 84 | 12% |
| Clicking | 56 | 8% |
| Other | 3 | 0% |
| **Total** | **717** | 100% |

## Figures

**Time budget for every target**: one stacked bar per target; shows which targets were slow and why.

![Time budget](figures/time_budget.png)

**Arm**: move time against travel distance, and how much error the first move leaves behind.

![Arm](figures/arm.png)

**Latency**: reaction time from camera frame to arm motion, and detection cost per frame.

![Latency](figures/latency.png)
