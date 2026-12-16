# LeShell benchmark results

[Project page](https://johnnyboy1013.github.io/leshell-project/#results) · [Success rates (CSV)](benchmarks.csv) · [Execution efficiency (CSV)](efficiency.csv) · [LeShell by seed](success.json)

## Closed-loop success

Table 1 reports success (%) as the mean ± sample standard deviation over seeds 42–46. Each seed contributes 50 episodes per task. We pool the four tasks within each seed before computing the average and standard deviation. The weights stay fixed across offsets.

Time is the mean latency for a 25-step window at the 25-step goal offset on one RTX 4090. GC-IDM\* predicts five actions at a time. Its 26.3 ms includes the decisions made within the window. LeShell uses CUDA Graph replay.

Fast-LeWM, Fast-LeWM + SC, Sub-JEPA and INTACT Direct use their authors’ pretrained checkpoints. The other learned methods use frozen LeWM representations. All methods share the evaluation cases.

### 25-step offset · 50-step budget

| Method | TwoRoom | Push-T | Reacher | OGBench-Cube | Average | Time (ms) |
|:---|---:|---:|---:|---:|---:|---:|
| Random | 24.0 ± 1.4 | 5.2 ± 2.7 | 12.0 ± 4.7 | 47.6 ± 3.8 | 22.2 ± 1.8 | 0.02 |
| Fast-LeWM | 92.0 ± 2.0 | 88.0 ± 2.0 | 81.6 ± 3.8 | 72.4 ± 6.2 | 83.5 ± 2.5 | 134.8 |
| Fast-LeWM + SC | 91.6 ± 3.3 | 90.0 ± 3.2 | 81.6 ± 3.0 | 75.2 ± 5.2 | 84.6 ± 2.1 | 383.0 |
| Sub-JEPA | 92.8 ± 1.8 | 94.0 ± 2.4 | 86.0 ± 3.2 | 76.8 ± 3.0 | 87.4 ± 1.1 | 452.7 |
| INTACT Direct | 98.0 ± 1.4 | 72.4 ± 9.8 | 97.6 ± 2.6 | 92.0 ± 3.2 | 90.0 ± 2.7 | 38.3 |
| GCBC | 99.6 ± 0.9 | 78.0 ± 5.8 | 26.4 ± 6.5 | 94.4 ± 3.3 | 74.6 ± 2.1 | 2.69 |
| GCIVL | 98.4 ± 0.9 | 83.6 ± 3.6 | 56.4 ± 10.1 | 98.0 ± 2.0 | 84.1 ± 2.3 | 2.64 |
| GCIQL | 99.6 ± 0.9 | 60.8 ± 3.3 | 68.0 ± 8.5 | 97.2 ± 2.3 | 81.4 ± 2.5 | 2.65 |
| LeWM + CEM | 87.2 ± 4.4 | 86.4 ± 5.5 | 97.6 ± 1.7 | 64.0 ± 4.0 | 83.8 ± 1.9 | 343.7 |
| iCEM | 93.6 ± 2.2 | 51.6 ± 5.5 | 94.0 ± 3.2 | 63.6 ± 3.0 | 75.7 ± 1.2 | 340.3 |
| LePlanner | 97.2 ± 3.3 | 89.2 ± 4.4 | 98.8 ± 1.8 | 83.6 ± 5.9 | 92.2 ± 2.4 | 30.2 |
| GC-IDM\* | 100.0 ± 0.0 | 87.6 ± 2.6 | 97.2 ± 2.3 | 96.0 ± 2.8 | 95.2 ± 1.3 | 26.3 |
| LeFlow | 99.2 ± 1.1 | 94.0 ± 5.5 | 89.2 ± 7.0 | 100.0 ± 0.0 | 95.6 ± 1.6 | 22.8 |
| **LeShell** | **99.6 ± 0.9** | **94.4 ± 4.6** | **100.0 ± 0.0** | **99.6 ± 0.9** | **98.4 ± 1.1** | **7.0** |

### 50-step offset · 100-step budget

| Method | TwoRoom | Push-T | Reacher | OGBench-Cube | Average |
|:---|---:|---:|---:|---:|---:|
| Random | 8.8 ± 3.0 | 1.6 ± 0.9 | 10.0 ± 3.2 | 38.4 ± 9.5 | 14.7 ± 2.8 |
| Fast-LeWM | 74.4 ± 5.2 | 44.0 ± 4.5 | 96.0 ± 2.4 | 61.6 ± 5.9 | 69.0 ± 2.7 |
| Fast-LeWM + SC | 69.6 ± 3.6 | 44.4 ± 5.0 | 94.8 ± 2.3 | 62.8 ± 5.6 | 67.9 ± 2.4 |
| Sub-JEPA | 62.4 ± 5.0 | 48.8 ± 4.8 | 93.6 ± 5.2 | 63.6 ± 5.2 | 67.1 ± 1.3 |
| INTACT Direct | 97.6 ± 3.3 | 38.4 ± 4.3 | 98.0 ± 2.4 | 71.2 ± 5.2 | 76.3 ± 1.4 |
| GCBC | 98.0 ± 2.4 | 60.8 ± 2.7 | 55.6 ± 8.3 | 92.4 ± 5.2 | 76.7 ± 2.7 |
| GCIVL | 98.4 ± 1.7 | 65.6 ± 5.0 | 74.8 ± 4.1 | 92.0 ± 2.4 | 82.7 ± 1.5 |
| GCIQL | 94.8 ± 2.7 | 30.0 ± 3.2 | 82.4 ± 2.6 | 76.4 ± 7.9 | 70.9 ± 2.3 |
| LeWM + CEM | 61.2 ± 5.4 | 48.0 ± 6.3 | 94.0 ± 3.7 | 60.8 ± 2.3 | 66.0 ± 1.9 |
| iCEM | 63.6 ± 4.6 | 27.6 ± 9.7 | 97.6 ± 2.2 | 57.6 ± 7.5 | 61.6 ± 1.7 |
| LePlanner | 94.0 ± 3.2 | 39.2 ± 6.9 | 94.0 ± 3.2 | 65.2 ± 5.0 | 73.1 ± 2.0 |
| GC-IDM\* | 100.0 ± 0.0 | 75.6 ± 4.3 | 97.2 ± 2.3 | 90.8 ± 3.0 | 90.9 ± 1.7 |
| LeFlow | 98.8 ± 1.8 | 58.0 ± 3.2 | 98.8 ± 1.1 | 80.8 ± 6.4 | 84.1 ± 1.8 |
| **LeShell** | **100.0 ± 0.0** | **79.2 ± 3.9** | **100.0 ± 0.0** | **97.2 ± 1.1** | **94.1 ± 0.9** |

### 75-step offset · 150-step budget

| Method | TwoRoom | Push-T | Reacher | OGBench-Cube | Average |
|:---|---:|---:|---:|---:|---:|
| Random | 2.4 ± 1.7 | 0.8 ± 1.8 | 11.6 ± 3.6 | 39.2 ± 7.4 | 13.5 ± 2.5 |
| Fast-LeWM | 58.0 ± 11.7 | 28.8 ± 2.3 | 93.2 ± 2.7 | 67.6 ± 6.7 | 61.9 ± 3.6 |
| Fast-LeWM + SC | 49.2 ± 11.7 | 28.0 ± 3.5 | 92.8 ± 3.9 | 70.8 ± 5.6 | 60.2 ± 4.1 |
| Sub-JEPA | 32.8 ± 5.2 | 23.6 ± 1.7 | 88.8 ± 4.4 | 72.8 ± 2.3 | 54.5 ± 2.5 |
| INTACT Direct | 79.2 ± 5.8 | 19.2 ± 7.3 | 98.8 ± 1.1 | 74.4 ± 6.5 | 67.9 ± 2.4 |
| GCBC | 97.6 ± 2.2 | 45.6 ± 3.3 | 63.2 ± 7.7 | 94.0 ± 2.4 | 75.1 ± 2.7 |
| GCIVL | 94.0 ± 3.2 | 42.8 ± 6.4 | 82.0 ± 2.0 | 88.8 ± 4.1 | 76.9 ± 1.0 |
| GCIQL | 92.4 ± 2.6 | 12.8 ± 2.7 | 83.6 ± 7.9 | 83.2 ± 4.1 | 68.0 ± 1.7 |
| LeWM + CEM | 36.8 ± 6.4 | 24.0 ± 4.9 | 88.4 ± 2.6 | 64.8 ± 5.4 | 53.5 ± 1.8 |
| iCEM | 45.6 ± 5.0 | 16.8 ± 6.7 | 97.2 ± 2.3 | 64.8 ± 7.3 | 56.1 ± 2.5 |
| LePlanner | 80.0 ± 3.2 | 20.8 ± 2.3 | 90.4 ± 3.6 | 80.0 ± 4.2 | 67.8 ± 2.0 |
| GC-IDM\* | 99.2 ± 1.1 | 64.0 ± 8.1 | 95.6 ± 2.6 | 84.0 ± 5.1 | 85.7 ± 2.4 |
| LeFlow | 92.8 ± 2.7 | 33.6 ± 9.0 | 97.6 ± 0.9 | 78.4 ± 2.2 | 75.6 ± 2.2 |
| **LeShell** | **100.0 ± 0.0** | **69.6 ± 6.5** | **100.0 ± 0.0** | **97.6 ± 1.7** | **91.8 ± 1.7** |

## Execution efficiency

Table 2 counts success by the goal offset, without extra recovery steps. The adjacent mean counts executed steps across all 1,000 episodes under the full budget. Failures contribute the full 50, 100 or 150 steps.

| Method | ≤25 (%) | Steps | ≤50 (%) | Steps | ≤75 (%) | Steps |
|:---|---:|---:|---:|---:|---:|---:|
| Random | 19.5 | 40.8 | 12.3 | 88.0 | 11.9 | 132.4 |
| Fast-LeWM | 72.6 | 24.1 | 63.1 | 49.2 | 57.3 | 77.6 |
| Fast-LeWM + SC | 74.6 | 24.0 | 61.5 | 50.1 | 56.8 | 78.5 |
| Sub-JEPA | 75.7 | 23.2 | 61.6 | 50.0 | 52.5 | 84.1 |
| INTACT Direct | 65.5 | 19.6 | 70.3 | 42.4 | 65.4 | 68.5 |
| GCBC | 63.0 | 26.6 | 61.1 | 53.3 | 60.3 | 78.4 |
| GCIVL | 70.1 | 23.9 | 68.4 | 48.0 | 65.3 | 73.2 |
| GCIQL | 66.9 | 24.6 | 64.1 | 49.9 | 64.2 | 71.8 |
| LeWM + CEM | 65.9 | 25.6 | 61.8 | 51.1 | 51.6 | 85.7 |
| iCEM | 57.0 | 27.4 | 57.8 | 53.5 | 53.7 | 82.3 |
| LePlanner | 80.0 | 16.1 | 71.2 | 39.8 | 66.1 | 62.6 |
| GC-IDM\* | 25.2 | 33.6 | 17.9 | 74.6 | 23.8 | 105.3 |
| LeFlow | 83.6 | 20.5 | 77.3 | 37.4 | 73.5 | 60.4 |
| **LeShell** | **85.1** | **16.7** | **92.5** | **29.1** | **89.6** | **41.6** |

[LeShell per-task results, first-plan success and mean steps](results.md)
