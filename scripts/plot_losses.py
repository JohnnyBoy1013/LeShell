"""Plot unsmoothed training and validation losses for both LeShell modules."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

TASKS = ("tworoom", "pusht", "reacher", "cube")
TITLES = ("TwoRoom", "Push-T", "Reacher", "OGBench-Cube")
WIDTH, HEIGHT = 486, 148
INK, TEXT, RULE, GRID = "#111B31", "#34435A", "#8493AB", "#C8D3E2"
BLUE, TEAL = "#2C50CC", "#008374"
TRAIN, VALID = (0, (2.45, 1.62)), "-"
mpl.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 7.1,
    "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
    "ps.fonttype": 42, "svg.fonttype": "none", "svg.hashsalt": "leshell",
    "axes.linewidth": .53, "axes.edgecolor": RULE, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "text.color": INK, "xtick.color": TEXT, "ytick.color": TEXT,
    "xtick.major.size": 2, "ytick.major.size": 2,
    "xtick.major.width": .53, "ytick.major.width": .53,
    "xtick.major.pad": 1.8, "ytick.major.pad": 1.6,
    "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "lines.dash_capstyle": "round", "lines.dash_joinstyle": "round",
    "path.simplify": False, "savefig.facecolor": "white",
})


def read_history(folder, task, head):
    root = folder / task
    fit = json.loads((root / "fit.json").read_text())
    trace = [json.loads(line) for line in (root / f"{head}.jsonl").read_text().splitlines()]
    expected = [*range(157, 12500, 157), 12500]
    if [r["update"] for r in trace] != expected:
        raise ValueError(f"Incomplete {task} {head} history")
    if [r["window_start"] for r in trace] != [1, *(k+1 for k in expected[:-1])]:
        raise ValueError("Gaps in training windows")
    values = np.array([[r["train"], r["validation"]] for r in trace])
    run = fit["runs"][head]
    if (fit["task"] != task or not np.isfinite(values).all()
            or run["selected"] != expected[values[:, 1].argmin()]
            or values[:, 1].min() != run["best_validation"]):
        raise ValueError(f"Mismatch between training history and checkpoint for {task} {head}")
    return trace


def collect(folder):
    flat, data = [], {}
    for task in TASKS:
        data[task] = {}
        for head, metric in [("proposal", "nll_per_action_dimension"), ("value", "log1p_step_mse")]:
            trace = read_history(folder, task, head)
            x, train, val = np.array([[r["update"], r["train"], r["validation"]] for r in trace]).T
            data[task][head] = (x/1000, train, val)
            for row in trace:
                flat.append(dict(task=task, head=head, metric=metric, **row))
    return data, flat


# The left axis measures the signed per-dimension NLL. The right axis
# measures MSE on log(1 + steps). No loss is rescaled or smoothed.
SCALES = [
    ((1.10,1.20,1.30,1.40),(.2,.3,.4,.5),(.12,.36)),
    ((-.4,0.,.4),(.05,.20,.35),(.15,.18)),
    ((1.32,1.36,1.40,1.44),(.4,.5,.6,.7),(.14,.60)),
    ((0,.25,.50),(.15,.35,.55),(.13,.50)),
]
TRAIN_BLUE, TRAIN_TEAL = "#818BE7", "#29B6A0"

def legend(fig):
    for left, label, color, pale in (
            (38, r"$\pi_\theta$  NLL (left)", BLUE, TRAIN_BLUE),
            (257, r"$V_\phi$  MSE (right)", TEAL, TRAIN_TEAL)):
        top = 1-8.5/HEIGHT
        fig.text(left/WIDTH, top, label, color=color, va="center", fontsize=8.25)
        for dx, text, line, style in [(76, "Train", pale, TRAIN), (130, "Validation", color, VALID)]:
            x = (left+dx)/WIDTH
            fig.add_artist(Line2D([x,x+17/WIDTH], [top,top], color=line, ls=style,
                                  lw=1.5, transform=fig.transFigure))
            fig.text(x+21/WIDTH, top, text, va="center", fontsize=8.)


def plot_pair(ax, values, color, width=1.15):
    x, train, validation = values
    a = ax.plot(x, validation, c=color, lw=width, ls=VALID, zorder=3)[0]
    b = ax.plot(x, train, c=TRAIN_BLUE if color==BLUE else TRAIN_TEAL, lw=width*.94, ls=TRAIN, zorder=4)[0]
    return a, b


def draw(data):
    fig = plt.figure(figsize=(WIDTH/72, HEIGHT/72), dpi=160)
    legend(fig)
    for i, task in enumerate(TASKS):
        left, wide = 20.5+121.5*i, 80.3
        ax = fig.add_axes([left/WIDTH, 40/HEIGHT, wide/WIDTH, (HEIGHT-60)/HEIGHT])
        ax.set_xlim(0, 12.8)
        ax.set_xticks([0,4,8,12.5], ["0","4","8","12.5"])
        ax.set_axisbelow(True)
        ax.tick_params(axis="x", labelsize=6.85, color=RULE)
        ax.grid(axis="y", ls=(0,(1.5,2.1)), lw=.5, color=GRID)
        ax.set_xlabel(r"Updates ($\times 10^3$)", fontsize=7.1, labelpad=1.5)
        fig.text((left+wide/2)/WIDTH, 6/HEIGHT, f"({chr(97+i)}) {TITLES[i]}",
                 ha="center", va="center", fontsize=8.25, weight="bold")
        right = ax.twinx()
        right.spines["left"].set_visible(False)
        right.spines["bottom"].set_visible(False)
        right.spines["right"].set_visible(True)
        for j, (axis, head, color) in enumerate(((ax,"proposal",BLUE), (right,"value",TEAL))):
            trace = data[task][head]
            ticks = SCALES[i][j]
            lo,hi = SCALES[i][2]
            step = ticks[1] - ticks[0]
            axis.set_ylim(ticks[0]-lo*step,ticks[-1]+hi*step)
            axis.set_yticks(ticks)
            lower,upper = axis.get_ylim()
            # Keep the paper scales for matching runs. Expand if a new run exceeds them.
            if lower >= np.min(trace[1:]) or upper <= np.max(trace[1:]):
                axis.set_ylim(*limits(trace))
                axis.yaxis.set_major_locator(mpl.ticker.MaxNLocator(4))
            side = axis.spines["right" if j else "left"]
            side.set_color(color)
            side.set_alpha(.6)
            axis.tick_params(axis="y", colors=color, labelsize=6.45, length=1.75,pad=1.45)
            plot_pair(axis, trace, color, 1.25)
    return fig


def limits(trace):
    low = np.min(trace[1:])
    high = np.max(trace[1:])
    span = max(high-low, 1e-6)
    return low - .07*span, high + .06*span


def export(folder, out):
    data, rows = collect(folder)
    out.mkdir(parents=True, exist_ok=True)
    with (out/"training_curves.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    fig = draw(data)
    path = out / "fig_training_curves"
    title = "LeShell training and validation losses"
    fig.savefig(path.with_suffix(".pdf"), metadata={"Title":title,"CreationDate":None})
    fig.savefig(path.with_suffix(".svg"), metadata={"Title":title,"Date":None})
    fig.savefig(path.with_suffix(".png"), dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.runs, args.output)
