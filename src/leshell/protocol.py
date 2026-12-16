"""Validate the paper splits, task configuration and sealed evaluation windows."""
from pathlib import Path
import json
import h5py
import yaml

from .data import episode_layout, layout_sha256, validate_split, sealed_eval
from .world import sha256

ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = ROOT / "protocol"
TASKS = ("tworoom", "pusht", "reacher", "cube")
SEEDS = (42, 43, 44, 45, 46)
OFFSETS = (25, 50, 75)


def checked_json(path, checksum):
    if sha256(path) != checksum:
        raise ValueError(f"Unexpected SHA-256 for {path.name}")
    return json.loads(path.read_text())


def task_spec(task):
    lock = json.loads((PROTOCOL / "checksums.json").read_text())[task]
    path = ROOT / "configs" / f"{task}.yaml"
    if sha256(path) != lock["config_sha256"]:
        raise ValueError(f"Unexpected settings for {task}")
    return lock, yaml.safe_load(path.read_text())


def dataset_spec(task, path):
    lock, config = task_spec(task)
    split = checked_json(PROTOCOL / "splits" / f"{task}.json", lock["split_sha256"])
    with h5py.File(path, "r") as src:
        offsets, lengths = episode_layout(src)
    if layout_sha256(lengths) != lock["layout_sha256"]:
        raise ValueError("Dataset and reference layout disagree.")
    validate_split(split, len(lengths))
    return lock, config, split, offsets, lengths


def batches(task, offset, split, offsets, lengths, seeds=SEEDS, count=50):
    lock, _ = task_spec(task)
    path = PROTOCOL / "cases" / str(offset) / f"{task}.json"
    manifest = checked_json(path, lock["cases_sha256"][str(offset)])
    if manifest["task"] != task or manifest["split_sha256"] != lock["case_split_id"]:
        raise ValueError("Unexpected case manifest or source split identifier.")
    if set(map(int, manifest["cases"])) != set(SEEDS) or any(
            len(rows) != 50 for rows in manifest["cases"].values()):
        raise ValueError("Expected five seeds and 50 episodes per seed.")
    yield from sealed_eval(manifest["cases"], offsets, lengths, split["eval_episodes"],
                           offset, seeds, count)
