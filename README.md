<p align="center">
  <a href="https://johnnyboy1013.github.io/leshell-project/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="media/leshell-dark.png">
      <img src="media/leshell.png" width="100%" alt="LeShell: Planning on the Gaussian Shell of LeWorldModel. A schematic search moves from the equator toward the goal at the pole.">
    </picture>
  </a>
</p>

<p align="center">
  <strong><a href="https://johnnyboy1013.github.io/">Kai Lv</a></strong><sup>1</sup> &nbsp; · &nbsp;
  <strong><a href="https://hengfan2010.github.io/">Heng Fan</a></strong><sup>2</sup> &nbsp; · &nbsp;
  <strong><a href="https://xingpingdong.github.io/">Xingping Dong</a></strong><sup>1,†</sup><br>
  <sup>1</sup> School of Computer Science, Wuhan University<br>
  <sup>2</sup> Department of Computer Science and Engineering, University of North Texas<br>
  <sub>† Corresponding author</sub>
</p>

<p align="center">
  <a href="https://johnnyboy1013.github.io/leshell-project/"><img src="media/project.svg" alt="Project page"></a>
  <a href="https://github.com/JohnnyBoy1013/LeShell/releases/tag/v0.1.0"><img src="media/checkpoints.svg" alt="Checkpoints"></a>
  <a href="#quick-start"><img src="media/start.svg" alt="Quick start"></a>
  <a href="#results"><img src="media/results.svg" alt="Results"></a>
  <a href="#citation"><img src="media/cite.svg" alt="BibTeX"></a>
</p>

**LeShell** plans from a current image to a goal image with a frozen [LeWorldModel](https://huggingface.co/collections/quentinll/lewm). It learns which actions to try and how many steps remain from the same offline trajectories.

[![Four recorded rollouts with synchronized goal-relative trajectories on TwoRoom, Push-T, Reacher and OGBench-Cube](media/rollouts.gif)](https://johnnyboy1013.github.io/leshell-project/#rollouts)

[Inspect the four rollouts](https://johnnyboy1013.github.io/leshell-project/#rollouts) · [Watch the video](docs/media/rollouts.mp4)

Each clip shows a held-out episode with a 75-step goal offset. The marker tracks the current observation, the star marks the goal, and the blue dots show validation frames. Each point preserves its angle to the goal in 192 dimensions. Longitude shows temporal order.

## Results

With **116 predictor calls per decision**, LeShell plans 25 actions in **7.0 ms** on one RTX 4090 at the standard offset. The same weights and search budget apply at every offset.

| Offset | TwoRoom | Push-T | Reacher | OGBench-Cube | Average |
|---:|---:|---:|---:|---:|---:|
| 25 | 99.6 ± 0.9 | 94.4 ± 4.6 | 100.0 ± 0.0 | 99.6 ± 0.9 | **98.4 ± 1.1** |
| 50 | 100.0 ± 0.0 | 79.2 ± 3.9 | 100.0 ± 0.0 | 97.2 ± 1.1 | **94.1 ± 0.9** |
| 75 | 100.0 ± 0.0 | 69.6 ± 6.5 | 100.0 ± 0.0 | 97.6 ± 1.7 | **91.8 ± 1.7** |

Closed-loop success (%) is the mean ± sample standard deviation over five seeds. Each offset uses 1,000 episodes with a budget of twice the goal offset.

<details>
<summary><strong>Compare all 14 methods</strong> · Four-task success (%) and decision time</summary>

| Method | 25 steps | 50 steps | 75 steps | Time (ms) |
|:---|---:|---:|---:|---:|
| Random | 22.2 ± 1.8 | 14.7 ± 2.8 | 13.5 ± 2.5 | 0.02 |
| Fast-LeWM | 83.5 ± 2.5 | 69.0 ± 2.7 | 61.9 ± 3.6 | 134.8 |
| Fast-LeWM + SC | 84.6 ± 2.1 | 67.9 ± 2.4 | 60.2 ± 4.1 | 383.0 |
| Sub-JEPA | 87.4 ± 1.1 | 67.1 ± 1.3 | 54.5 ± 2.5 | 452.7 |
| INTACT Direct | 90.0 ± 2.7 | 76.3 ± 1.4 | 67.9 ± 2.4 | 38.3 |
| GCBC | 74.6 ± 2.1 | 76.7 ± 2.7 | 75.1 ± 2.7 | 2.69 |
| GCIVL | 84.1 ± 2.3 | 82.7 ± 1.5 | 76.9 ± 1.0 | 2.64 |
| GCIQL | 81.4 ± 2.5 | 70.9 ± 2.3 | 68.0 ± 1.7 | 2.65 |
| LeWM + CEM | 83.8 ± 1.9 | 66.0 ± 1.9 | 53.5 ± 1.8 | 343.7 |
| iCEM | 75.7 ± 1.2 | 61.6 ± 1.7 | 56.1 ± 2.5 | 340.3 |
| LePlanner | 92.2 ± 2.4 | 73.1 ± 2.0 | 67.8 ± 2.0 | 30.2 |
| GC-IDM\* | 95.2 ± 1.3 | 90.9 ± 1.7 | 85.7 ± 2.4 | 26.3 |
| LeFlow | 95.6 ± 1.6 | 84.1 ± 1.8 | 75.6 ± 2.2 | 22.8 |
| **LeShell** | **98.4 ± 1.1** | **94.1 ± 0.9** | **91.8 ± 1.7** | **7.0** |

Time is measured per 25-step window at the 25-step offset. GC-IDM\* predicts five actions at a time, so its time accumulates the decisions within that window.

</details>

[Full results and strict budgets](docs/data/comparison.md) · [Per-seed scores](docs/data/success.json) · [Success CSV](docs/data/benchmarks.csv) · [Efficiency CSV](docs/data/efficiency.csv)

## Method

Far from the goal, predicted states often have nearly identical Euclidean distances to it. LeShell uses the estimated number of remaining steps to distinguish these candidates.

[![Offline training and planning with the action proposal, frozen LeWM predictor and remaining-step estimator](docs/assets/figures/method.png)](docs/assets/figures/method.pdf)

**Action-Proposal Beam Search** draws four actions per active state from a goal-conditioned Gaussian mixture. Each first action starts its own group. At intermediate depths, each group keeps the two trajectories with the lowest remaining-step estimates.

**Progress-Aware Guidance** switches to Euclidean distance for terminal selection when any predicted endpoint lies within √192 of the goal. Otherwise, it selects the endpoint with the fewest estimated steps remaining.

[Planner](src/leshell/beam.py) · [Networks](src/leshell/model.py) · [Training curves](docs/assets/figures/fig_training_curves.pdf) · [Evaluation protocol](protocol)

## Quick start

To verify the reported results on CPU, download all four [release assets](https://github.com/JohnnyBoy1013/LeShell/releases/tag/v0.1.0) into `../published/`. Run the following from the repository root with Python 3.10 on Linux.

```bash
python3.10 -m venv ../leshell-env
source ../leshell-env/bin/activate
python -m pip install -e '.[test,figures]'

(cd ../published && sha256sum -c SHA256SUMS)
unzip -n ../published/LeShell_checkpoints.zip -d ../published
unzip -n ../published/LeShell_evaluation.zip -d ../published
python scripts/summarize.py --runs ../published/runs
```

The summary checks the four planner files and all 3,000 evaluation records against the saved protocol. It writes `summary.md` and `summary.json` under `../published/runs/`.

## Train and evaluate

| Goal | Instructions |
|:---|:---|
| Run one Push-T episode on a GPU | [Inputs](docs/reproduction.md#inputs) · [Released checkpoints](docs/reproduction.md#run-one-episode) |
| Train both modules from scratch | [Prepare, train and evaluate](docs/reproduction.md#train-and-evaluate) |
| Regenerate the loss curves | [Plot the training logs](docs/reproduction.md#training-curves) |
| Compare the release with the original run | [Reproduction checks](docs/reproduction.md#reproduction-checks) |

## Citation

```bibtex
@misc{lv2026leshell,
  title  = {{LeShell}: Planning on the Gaussian Shell of LeWorldModel},
  author = {Lv, Kai and Fan, Heng and Dong, Xingping},
  year   = {2026},
  url    = {https://johnnyboy1013.github.io/leshell-project/}
}
```

## Acknowledgments

LeShell builds on [LeWorldModel](https://huggingface.co/collections/quentinll/lewm), [Stable WorldModel](https://pypi.org/project/stable-worldmodel/) and [OGBench](https://github.com/seohongpark/ogbench). The [local project page](docs/reproduction.md#offline-project-page) uses [Inter](docs/assets/fonts/inter-OFL.txt) and [Manrope](docs/assets/fonts/manrope-OFL.txt).
