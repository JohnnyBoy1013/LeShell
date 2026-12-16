# LeShell closed-loop results

Each cell gives the mean and sample standard deviation across five seeds.
The average pools four equally sized tasks within each seed.
Failed episodes count for the full step budget.

## Full-budget success (%)

| Offset | TwoRoom | Push-T | Reacher | OGBench-Cube | Average |
|---:|---:|---:|---:|---:|---:|
| 25 | 99.6 ± 0.9 | 94.4 ± 4.6 | 100.0 ± 0.0 | 99.6 ± 0.9 | 98.4 ± 1.1 |
| 50 | 100.0 ± 0.0 | 79.2 ± 3.9 | 100.0 ± 0.0 | 97.2 ± 1.1 | 94.1 ± 0.9 |
| 75 | 100.0 ± 0.0 | 69.6 ± 6.5 | 100.0 ± 0.0 | 97.6 ± 1.7 | 91.8 ± 1.7 |

## Success within the target offset (%)

| Offset | TwoRoom | Push-T | Reacher | OGBench-Cube | Average |
|---:|---:|---:|---:|---:|---:|
| 25 | 99.6 ± 0.9 | 86.8 ± 4.8 | 54.8 ± 7.2 | 99.2 ± 1.1 | 85.1 ± 0.9 |
| 50 | 99.6 ± 0.9 | 73.2 ± 5.0 | 100.0 ± 0.0 | 97.2 ± 1.1 | 92.5 ± 1.0 |
| 75 | 99.6 ± 0.9 | 61.6 ± 7.5 | 100.0 ± 0.0 | 97.2 ± 1.1 | 89.6 ± 1.8 |

## First-plan success (%)

| Offset | TwoRoom | Push-T | Reacher | OGBench-Cube | Average |
|---:|---:|---:|---:|---:|---:|
| 25 | 99.6 ± 0.9 | 86.8 ± 4.8 | 54.8 ± 7.2 | 99.2 ± 1.1 | 85.1 ± 0.9 |
| 50 | 83.2 ± 4.8 | 8.4 ± 3.6 | 46.4 ± 7.0 | 69.2 ± 7.0 | 51.8 ± 2.5 |
| 75 | 38.8 ± 6.7 | 4.8 ± 1.8 | 44.0 ± 9.1 | 73.6 ± 4.3 | 40.3 ± 2.1 |

## Executed environment steps

| Offset | TwoRoom | Push-T | Reacher | OGBench-Cube | Average |
|---:|---:|---:|---:|---:|---:|
| 25 | 10.5 ± 0.6 | 22.9 ± 1.5 | 22.6 ± 1.6 | 11.1 ± 1.0 | 16.7 ± 0.4 |
| 50 | 19.3 ± 0.5 | 53.2 ± 2.8 | 24.8 ± 0.7 | 19.1 ± 2.1 | 29.1 ± 0.9 |
| 75 | 29.9 ± 1.2 | 88.4 ± 7.3 | 26.3 ± 1.0 | 21.9 ± 2.4 | 41.6 ± 1.7 |
