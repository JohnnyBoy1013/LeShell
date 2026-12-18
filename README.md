<p align="center">
  <a href="https://johnnyboy1013.github.io/leshell-project/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset=".github/readme/leshell-dark.png">
      <img src=".github/readme/leshell.png" width="100%" alt="LeShell: Planning on the Gaussian Shell of LeWorldModel. A schematic search moves from the equator toward the goal at the pole.">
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
  <a href="https://johnnyboy1013.github.io/leshell-project/"><img src=".github/readme/project.svg" alt="Project page"></a>
  <a href="https://arxiv.org/abs/2612.27309"><img src=".github/readme/arxiv.svg" alt="LeShell on arXiv"></a>
  <a href="https://github.com/JohnnyBoy1013/LeShell/releases/tag/v0.1.0"><img src=".github/readme/checkpoints.svg" alt="Checkpoints"></a>
  <a href="#quick-start"><img src=".github/readme/start.svg" alt="Quick start"></a>
  <a href="#results"><img src=".github/readme/results.svg" alt="Results"></a>
  <a href="#citation"><img src=".github/readme/cite.svg" alt="BibTeX"></a>
</p>

**LeShell** plans from a current image to a goal image using a frozen [LeWorldModel](https://huggingface.co/collections/quentinll/lewm). From the same offline trajectories, it learns which actions to try and how many steps remain.

[![Four recorded rollouts with synchronized goal-relative trajectories on TwoRoom, Push-T, Reacher and OGBench-Cube](.github/readme/rollouts.gif)](https://johnnyboy1013.github.io/leshell-project/#rollouts)

[Inspect the four rollouts](https://johnnyboy1013.github.io/leshell-project/#rollouts) · [Watch the video](https://johnnyboy1013.github.io/leshell-project/media/rollouts.mp4)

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

[Full results and strict budgets](https://johnnyboy1013.github.io/leshell-project/#results) · [Per-seed scores](https://johnnyboy1013.github.io/leshell-project/data/success.json) · [Success CSV](https://johnnyboy1013.github.io/leshell-project/data/benchmarks.csv) · [Efficiency CSV](https://johnnyboy1013.github.io/leshell-project/data/efficiency.csv)

## Method

Far from the goal, predicted states often have nearly identical Euclidean distances to it. LeShell uses the estimated number of remaining steps to distinguish these candidates.

[![Offline training and planning with the action proposal, frozen LeWM predictor and remaining-step estimator](.github/readme/method.png)](https://johnnyboy1013.github.io/leshell-project/assets/figures/method.pdf)

**Action-Proposal Beam Search** draws four actions per active state from a goal-conditioned Gaussian mixture. Each first action starts its own group. At intermediate depths, each group keeps the two trajectories with the lowest remaining-step estimates.

**Progress-Aware Guidance** switches to Euclidean distance for terminal selection when any predicted endpoint lies within √192 of the goal. Otherwise, it selects the endpoint with the fewest estimated steps remaining.

[Planner](src/leshell/beam.py) · [Networks](src/leshell/model.py) · [Evaluation protocol](protocol)

## Quick start

Use Python 3.10 on Linux and a CUDA GPU with bfloat16 support for training and evaluation. Run the commands from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy
python -m pytest -q
```

### Data and models

Download the matching frozen model and HDF5 dataset from the [LeWM collection](https://huggingface.co/collections/quentinll/lewm). Each model directory must contain `config.json` and `weights.pt`. Keep the original episode order.

| Task | `--task` | LeWM model | Dataset |
|---|---|---|---|
| TwoRoom | `tworoom` | `quentinll/lewm-tworooms` | `tworoom.h5` |
| Push-T | `pusht` | `quentinll/lewm-pusht` | `pusht_expert_train.h5` |
| Reacher | `reacher` | `quentinll/lewm-reacher` | `reacher.h5` |
| OGBench-Cube | `cube` | `quentinll/lewm-cube` | `cube_single_expert.h5` |

The [protocol](protocol/) fixes the episode splits for the two LeShell modules (72% training, 8% validation, 20% evaluation), model checksums and evaluation cases.

### Train

Set the paths for one task. To skip training, extract `LeShell_checkpoints.zip` from [the release](https://github.com/JohnnyBoy1013/LeShell/releases/tag/v0.1.0) in the repository root, set the three variables below and go straight to [evaluation](#evaluate).

```bash
TASK=pusht
WORLD=../data/pusht/model
DATASET=../data/pusht/pusht_expert_train.h5

python scripts/prepare.py --task "$TASK" --dataset "$DATASET" --world "$WORLD" \
    --output ../prepared
python scripts/train.py --task "$TASK" --inputs ../prepared --world "$WORLD" \
    --output "runs/$TASK"
```

Each module trains for 12,500 updates. The trainer combines their best validation checkpoints in `runs/$TASK/planner.pt`.

### Evaluate

```bash
python scripts/evaluate.py --planner "runs/$TASK/planner.pt" \
    --world "$WORLD" --dataset "$DATASET" --output "runs/$TASK/eval"
```

For a single episode, add `--offsets 25 --seeds 42 --num-eval 1` and use a separate output directory.

The default search uses four proposals, four root groups, two trajectories per group and a five-step horizon (116 predictor calls per decision). Evaluation runs 250 episodes at each goal offset of 25, 50 and 75 steps, with execution budgets of 50, 100 and 150 steps. Use `--eager` to disable CUDA Graph replay.

After evaluating all four tasks, run `python scripts/summarize.py --runs runs`. It checks all 3,000 episodes and writes `runs/summary.json` and `runs/summary.md`.

## Citation

[arXiv:2612.27309](https://arxiv.org/abs/2612.27309) · [Paper PDF](https://arxiv.org/pdf/2612.27309)

```bibtex
@misc{lv2026leshellplanninggaussianshell,
  title={{LeShell: Planning on the Gaussian Shell of LeWorldModel}},
  author={Kai Lv and Heng Fan and Xingping Dong},
  year={2026},
  eprint={2612.27309},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2612.27309},
}
```

## Acknowledgments

LeShell builds on [LeWorldModel](https://huggingface.co/collections/quentinll/lewm), [Stable WorldModel](https://pypi.org/project/stable-worldmodel/) and [OGBench](https://github.com/seohongpark/ogbench).
