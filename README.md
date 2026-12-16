# [LeShell: Planning on the Gaussian Shell of LeWorldModel](https://johnnyboy1013.github.io/leshell-project/)

Kai Lv¹ · Heng Fan² · Xingping Dong¹†<br>
¹ School of Computer Science, Wuhan University<br>
² Department of Computer Science and Engineering, University of North Texas<br>
† Corresponding author

LeShell plans actions from a current image and a goal image. It trains an action proposal and a remaining-step estimator on offline trajectories, keeping LeWorldModel (LeWM) frozen. [Grouped beam search](src/leshell/beam.py) uses the estimator to prune trajectories and switches to Euclidean distance for terminal selection when the closest predicted endpoint is less than √192 from the goal in latent space.

## Install

Use Python 3.10 on Linux and a CUDA GPU with bfloat16 support for training and evaluation. Run the commands from the repository root.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[test]'
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl SDL_VIDEODRIVER=dummy
python -m pytest -q
```

## Data and models

Download the matching frozen model and HDF5 dataset from the [LeWM collection](https://huggingface.co/collections/quentinll/lewm). Each model directory must contain `config.json` and `weights.pt`. Keep the original episode order.

| Task | `--task` | LeWM model | Dataset |
|---|---|---|---|
| TwoRoom | `tworoom` | `quentinll/lewm-tworooms` | `tworoom.h5` |
| Push-T | `pusht` | `quentinll/lewm-pusht` | `pusht_expert_train.h5` |
| Reacher | `reacher` | `quentinll/lewm-reacher` | `reacher.h5` |
| OGBench-Cube | `cube` | `quentinll/lewm-cube` | `cube_single_expert.h5` |

The [protocol](protocol/) fixes the episode splits for the two LeShell modules (72% training, 8% validation, 20% evaluation), model checksums and evaluation cases.

## Train

Set the paths for one task. To use the [trained LeShell weights](https://github.com/JohnnyBoy1013/LeShell/releases/tag/v0.1.0), extract `LeShell_checkpoints.zip` into a clean checkout and skip the two Python commands.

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

## Evaluate

```bash
python scripts/evaluate.py --planner "runs/$TASK/planner.pt" \
    --world "$WORLD" --dataset "$DATASET" --output "runs/$TASK/eval"
```

The default search uses four proposals, four root groups, two trajectories per group and a five-step horizon (116 predictor calls per decision). Evaluation runs 250 episodes at each goal offset of 25, 50 and 75 steps, with execution budgets of 50, 100 and 150 steps. Use `--eager` to disable CUDA Graph replay.

After evaluating all four tasks, run `python scripts/summarize.py --runs runs`. It checks all 3,000 episodes and writes `runs/summary.json` and `runs/summary.md`.
