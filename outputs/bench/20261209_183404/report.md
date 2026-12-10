# SO-101 Gridshot benchmark: 20261209_183404

![Dashboard](figures/dashboard.png)

## Headline

| Metric | Value |
|---|---|
| Run length | 30.0 s |
| Targets hit | 45 (1 aborted) |
| Hit rate | 1.50 hits/s (90 per minute) |
| Time per target | 638 ms mean, 500 ms median, 966 ms p90 |
| Hit on first move | 53% of targets |
| Corrections per target | 0.63 |
| Reaction latency (frame to arm moving) | 53 ms mean, 81 ms p90 |
| Camera / detection rate | 36 fps / 34 fps |
| Detection time per frame | 6.5 ms (p95 7.5 ms) |
| Arm speed on first moves | 102 mm/s over 22.3 mm average |
| Re-homes | 0 |

## Time budget per target

Each target's time is split into exclusive phases, so the rows add up to the average time per target.

| Phase | ms | Share |
|---|---|---|
| Waiting for fresh frame | 214 | 34% |
| Planning + IK | 1 | 0% |
| Arm moving | 298 | 47% |
| Arm settling | 67 | 11% |
| Clicking | 56 | 9% |
| Other | 2 | 0% |
| **Total** | **638** | 100% |

## Figures

**Time budget for every target**: one stacked bar per target; shows which targets were slow and why.

![Time budget](figures/time_budget.png)

**Arm**: move time against travel distance, and how much error the first move leaves behind.

![Arm](figures/arm.png)

**Latency**: reaction time from camera frame to arm motion, and detection cost per frame.

![Latency](figures/latency.png)
