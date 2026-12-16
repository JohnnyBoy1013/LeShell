"""Aggregate the exact sealed workload, pooling tasks within each seed."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean, stdev

from leshell.protocol import PROTOCOL, TASKS, SEEDS, OFFSETS, checked_json, task_spec
from leshell.world import sha256

TITLES = ("TwoRoom", "Push-T", "Reacher", "OGBench-Cube", "Average")


def read_seed(root, task, offset, seed, planner_hash):
    lock, _ = task_spec(task)
    folder = root / task / "eval" / str(offset)
    record = json.loads((folder / f"{seed}.json").read_text())
    packet_hash = lock["cases_sha256"][str(offset)]
    packet = checked_json(PROTOCOL / "cases" / str(offset) / f"{task}.json", packet_hash)
    expected = dict(task=task, seed=seed, goal_offset=offset, eval_budget=offset * 2,
                    cases_sha256=packet_hash, split_sha256=lock["split_sha256"],
                    world_sha256=lock["world_sha256"], layout_sha256=lock["layout_sha256"],
                    planner_sha256=planner_hash, num_eval=50, K=4, branches=4, width=2,
                    horizon=5, stride=5, execute_steps=25, predictor_calls_per_plan=116)
    for key, value in expected.items():
        if record["protocol"].get(key) != value:
            raise ValueError(f"Invalid {key} in {folder}/{seed}.json")
    rows = record["rows"]
    cases = packet["cases"][str(seed)]
    if len(rows) != 50:
        raise ValueError(f"Expected exactly 50 cases for {task}, offset {offset}, seed {seed}.")
    for case, row in zip(cases, rows, strict=True):
        n = row["steps"]
        ok = row["success"]
        if (any(row.get(k) != value for k, value in case.items()) or type(ok) is not bool
                or type(n) is not int or not 1 <= n <= 2 * offset or (not ok and n != 2 * offset)
                or row["strict_success"] != (ok and n <= offset)
                or row["one_shot_success"] != (ok and n <= 25)
                or row["decisions"] != (n + 24) // 25
                or not re.fullmatch("[a-f0-9]{64}", row["action_sha256"])):
            raise ValueError(f"Inconsistent episode record in {folder}/{seed}.json")
    return record["protocol"]["cuda_graph"], rows


def metrics(by_seed):
    out = {}
    for field in ("success", "strict_success", "one_shot_success", "steps"):
        values = [mean(row[field] for row in batch) * (1 if field == "steps" else 100)
                  for batch in by_seed.values()]
        out[field] = dict(mean=mean(values), std=stdev(values),
                          by_seed=dict(zip(by_seed, values, strict=True)))
    out["episodes"] = sum(map(len, by_seed.values()))
    return out


def summarize(root):
    models = {task: sha256(root / task / "planner.pt") for task in TASKS}
    modes = set()
    result = {}
    for offset in OFFSETS:
        tasks = {}
        combined = {s: [] for s in SEEDS}
        for task in TASKS:
            rows = {}
            for seed in SEEDS:
                mode, rows[seed] = read_seed(root, task, offset, seed, models[task])
                modes.add(mode)
                combined[seed].extend(rows[seed])
            tasks[task] = metrics(rows)
        tasks["ALL"] = metrics(combined)
        result[offset] = tasks
    if len(modes) != 1:
        raise ValueError("Use the same execution mode for every evaluation.")
    return dict(planner_sha256=models, cuda_graph=modes.pop(),
                predictor_calls_per_decision=116, results=result)


def markdown(summary):
    lines = ["# LeShell closed-loop results", "",
             "Each cell gives the mean and sample standard deviation across five seeds.",
             "The average pools four equally sized tasks within each seed.",
             "Failed episodes count for the full step budget.", ""]
    for key, title in [("success", "Full-budget success (%)"),
                       ("strict_success", "Success within the target offset (%)"),
                       ("one_shot_success", "First-plan success (%)"),
                       ("steps", "Executed environment steps")]:
        lines.extend([f"## {title}", "", "| Offset | " + " | ".join(TITLES) + " |",
                      "|---:|---:|---:|---:|---:|---:|"])
        for h, reports in summary["results"].items():
            scores = [reports[t][key] for t in (*TASKS, "ALL")]
            cells = [f"{v['mean']:.1f} ± {v['std']:.1f}" for v in scores]
            lines.append(f"| {h} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(args.runs)
    (args.runs / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.runs / "summary.md").write_text(markdown(report))
    print(markdown(report))
