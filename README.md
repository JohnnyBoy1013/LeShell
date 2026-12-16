<p align="center"><img src="docs/assets/mark.svg" width="62" alt=""></p>

<h1 align="center">LeShell</h1>
<h3 align="center">Planning on the Gaussian Shell of LeWorldModel</h3>

<p align="center">
  <a href="https://johnnyboy1013.github.io/">Kai Lv</a> &nbsp; · &nbsp;
  <a href="https://xingpingdong.github.io/">Xingping Dong</a><sup>†</sup><br>
  School of Computer Science, Wuhan University<br>
  <sub>† Corresponding author</sub>
</p>

<p align="center">
  <a href="#project-page">Project page</a> &nbsp; · &nbsp;
  <a href="https://github.com/JohnnyBoy1013/LeShell/releases/tag/v0.1.0">Checkpoints and evaluation</a> &nbsp; · &nbsp;
  <a href="#train-and-evaluate">Training</a> &nbsp; · &nbsp;
  <a href="#citation">BibTeX</a>
</p>

![Recorded LeShell rollouts on TwoRoom, Push-T, Reacher and OGBench-Cube](media/rollouts.gif)

*One held-out example per task at a 75-step goal offset. These recordings play through three 25-step plans. Evaluation stops at first success.*

LeShell plans from a current image and a goal image with a frozen [LeWorldModel](https://huggingface.co/collections/quentinll/lewm). Far from the goal, many predicted states have nearly identical Euclidean distances. LeShell learns which actions to try and how much progress they make from the same offline trajectories.

## Results

| Goal offset | TwoRoom | Push-T | Reacher | OGBench-Cube | Average |
|---:|---:|---:|---:|---:|---:|
| 25 | 99.6 ± 0.9 | 94.4 ± 4.6 | 100.0 ± 0.0 | 99.6 ± 0.9 | **98.4 ± 1.1** |
| 50 | 100.0 ± 0.0 | 79.2 ± 3.9 | 100.0 ± 0.0 | 97.2 ± 1.1 | **94.1 ± 0.9** |
| 75 | 100.0 ± 0.0 | 69.6 ± 6.5 | 100.0 ± 0.0 | 97.6 ± 1.7 | **91.8 ± 1.7** |

Closed-loop success in percent, reported as the mean and sample standard deviation over five seeds. The 1,000 cases per offset have execution budgets of 50, 100 and 150 environment steps, respectively. All three offsets use the same weights.

**116 predictor calls per decision.** At the 25-step offset, the paper reports 7.0 ms with CUDA Graph replay and 17.1 ms with eager PyTorch on a single RTX 4090.

[Strict budgets and mean steps](docs/data/results.md) · [Per-seed scores](docs/data/success.json) · [Selected frozen LeWM baselines](docs/data/benchmarks.csv) · [Training curves](docs/assets/figures/fig_training_curves.pdf)

## Method

[![LeShell offline training and planning](docs/assets/figures/method.png)](docs/assets/figures/method.pdf)

**Action-Proposal Beam Search** expands each active state with four actions from a goal-conditioned Gaussian mixture. The first four successors start separate groups. At each intermediate depth, each group keeps its two highest-ranked trajectories.

**Progress-Aware Guidance** ranks predicted successors by estimated remaining steps. At the last depth, if any candidate lies within a latent distance of √192 from the goal, LeShell selects the closest one across all groups. Otherwise it uses the remaining-step estimator.

## Environment

Use Linux with Python 3.10 and a CUDA GPU supporting bfloat16. The reference run uses PyTorch 2.6.0 with CUDA 12.4 on an RTX 4090. Run commands at the repository root.

```bash
python3.10 -m venv ../leshell-env
source ../leshell-env/bin/activate
python -m pip install -e '.[test,figures]'
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy
python -m pytest -q -p no:cacheprovider
```

The tests check the paper splits, fixed goal cases, temporal Gaussian likelihood, first-hit labels, gradient isolation, search budget, and terminal rule. They can run on CPU.

## Inputs

Obtain the frozen model and the matching HDF5 dataset for each task from the [LeWM collection](https://huggingface.co/collections/quentinll/lewm). Keep the original episode order and decompress any compressed datasets. Each model directory contains `config.json` and `weights.pt`.

| Task | Argument | LeWM repository name | HDF5 file |
|---|---|---|---|
| TwoRoom | `tworoom` | `quentinll/lewm-tworooms` | `tworoom.h5` |
| Push-T | `pusht` | `quentinll/lewm-pusht` | `pusht_expert_train.h5` |
| Reacher | `reacher` | `quentinll/lewm-reacher` | `reacher.h5` |
| OGBench-Cube | `cube` | `quentinll/lewm-cube` | `cube_single_expert.h5` |

The manifests in `protocol/` identify the frozen checkpoint, layout, train/validation/evaluation episode IDs, and exact start and goal rows for each test seed. The checksums distinguish the distributed split file from the historical split identifier embedded in the case files. Evaluation verifies every episode and window against the distributed split. The 72% / 8% / 20% separation applies to the LeShell modules. The frozen LeWM uses its original pretrained weights.

## Use the released models

Download the [release assets](https://github.com/JohnnyBoy1013/LeShell/releases/tag/v0.1.0) to a separate directory such as `../published/`. The checkpoints include both trained LeShell modules. To run a single case, extract the checkpoint archive and set the matching input paths.

```bash
unzip ../published/LeShell_checkpoints.zip -d ../published
python scripts/evaluate.py \
    --planner ../published/runs/pusht/planner.pt \
    --world ../data/pusht/model \
    --dataset ../data/pusht/pusht_expert_train.h5 \
    --output ../smoke/pusht/eval --offsets 25 --seeds 42 --num-eval 1
```

To check the published numbers without a GPU, download all four release assets. The following commands verify the archives, combine the evaluation logs with the extracted checkpoints and regenerate the table and figure.

```bash
(cd ../published && sha256sum -c SHA256SUMS)
unzip ../published/LeShell_evaluation.zip -d ../published
python scripts/summarize.py --runs ../published/runs
python scripts/plot_losses.py --runs ../published/runs --output ../figures
```

The release was trained from scratch using cached features from the official LeWM checkpoints. The 3,000 success indicators match the original run. Planned-action hashes differ in 210 episodes, and execution lengths differ in two. The paired records are included in `checks/paired_episodes.csv` in the evaluation archive.

## Train and evaluate

Set the paths below for each task. Keep each run in its own directory. Both modules are initialized from scratch. The trainer never reads a previous planner.

```bash
TASK=pusht
DATASET="../data/pusht/pusht_expert_train.h5"
WORLD="../data/pusht/model"
INPUTS="../prepared"
RUNS="../runs"

python scripts/prepare.py --task "$TASK" --dataset "$DATASET" --world "$WORLD" \
    --output "$INPUTS"
python scripts/train.py --task "$TASK" --inputs "$INPUTS" --world "$WORLD" \
    --output "$RUNS/$TASK"
python scripts/evaluate.py --planner "$RUNS/$TASK/planner.pt" --dataset "$DATASET" \
    --world "$WORLD" --output "$RUNS/$TASK/eval"
```

Preparation encodes training and validation observations and computes statistics using training episodes. For fresh RGB encoding, the script disables cuDNN locally and uses the original row-aligned batches of 400, including the short final batch. It fills held-out slots with zeros without reading their images and discards features for those slots. This preserves the original bfloat16 batch shapes. If a row-aligned LeWM latent cache is already available, add `--latents-cache path/to/latents.npy` to the preparation command. Its sibling `encoding.json` must identify the model, dataset basename, total row count and latent dimension. Cached evaluation entries are excluded. Training verifies checksums for the prepared tensors and frozen weights.

For a short check, run the trainer with `--steps 157` and a separate output path. The paper run uses 12,500 updates per module. Each module has its own AdamW optimizer, cosine schedule, sampling generator and minimum-validation-loss checkpoint. The resulting `planner.pt` combines the two selected states. `proposal.jsonl` and `value.jsonl` each contain 80 training interval means and 80 validation losses. `fit.json` records the selected steps, seeds, and model hashes.

| Component | Seed | Objective | Validation |
|---|---:|---|---|
| Action proposal | 3073 | Four-component Gaussian mixture NLL per action dimension | 8,192 fixed pairs |
| Remaining-step estimator | 3072 | MSE on log(1 + first-hit steps) | 8,192 fixed pairs |

The estimator checks every primitive step, including step zero. Its training radius is 0.2 times the median five-step latent displacement over 160,000 sampled training starts. The value validation set is drawn after this calibration sample. The proposal draws its validation set from a fresh generator. The initialization code preserves the historical value network's RNG position. The temporary layers used to advance the RNG never receive a gradient. For exact numerical reproduction, the value estimator and evaluation use action statistics computed in source precision. Proposal training casts the actions to float32 before computing its statistics.

## Paper results and curves

Repeat the commands for all four task arguments, keeping the same `RUNS` directory. The plotting command only needs the two loss histories and `fit.json` for each task.

```bash
python scripts/plot_losses.py --runs "$RUNS" --output ../figures
python scripts/summarize.py --runs "$RUNS"
```

The figure includes every recorded point without smoothing. The left axis is the proposal NLL and the right axis is the estimator MSE. Each dashed line averages training batches since the previous validation. Solid lines use the fixed validation sets.

Evaluation runs the same planner for 25, 50 and 75 step goal offsets with budgets of 50, 100 and 150 environment steps. Four proposals, four root groups, two trajectories per group and a five-step horizon give 116 predictor calls per decision. The planner executes up to 25 controls before replanning. The terminal switch uses a fixed threshold of sqrt(192). CUDA Graph replay is enabled by default. Use `--eager` in a separate output directory to run the same search without graph capture.

Each offset contains 50 cases per task for each of the five seeds 42 through 46. The summary reports the mean and sample standard deviation after pooling the four tasks within each seed. The strict metric counts success by the target offset. Unsuccessful rollouts contribute the full budget to the mean step count.

## Project page

The [interactive project page](docs/index.html) is a static site with bundled fonts, images and rollout frames. Open `docs/index.html` in your browser, or serve the site at [localhost:8000](http://localhost:8000).

```bash
python -m http.server 8000 --bind 127.0.0.1 --directory docs
```

Select a task to inspect its observation and goal side by side. Scrub through the three planning rounds to inspect the terminal distance and the rule used in each round. The comparison table switches between all three goal offsets.

## Citation

```bibtex
@misc{lv2026leshell,
  title  = {{LeShell}: Planning on the Gaussian Shell of {LeWorldModel}},
  author = {Lv, Kai and Dong, Xingping},
  year   = {2026},
  url    = {https://github.com/JohnnyBoy1013/LeShell}
}
```

## Acknowledgments

LeShell builds on [LeWorldModel](https://huggingface.co/collections/quentinll/lewm), [Stable WorldModel](https://pypi.org/project/stable-worldmodel/) and [OGBench](https://github.com/seohongpark/ogbench). The project page uses [Inter](docs/assets/fonts/inter-OFL.txt) and [Manrope](docs/assets/fonts/manrope-OFL.txt) under their respective SIL Open Font Licenses.
