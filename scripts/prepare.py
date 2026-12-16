"""Prepare LeShell training inputs without reading held-out images or actions."""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import torch

from leshell.data import source_action_stats, _starts, _draw_pairs, episode_layout, train_data
from leshell.world import load_world, sha256

PROTOCOL = Path(__file__).resolve().parents[1] / "protocol"


def prepare(task, dataset, world, output, latents_cache=None):
    output.mkdir(parents=True, exist_ok=True)
    lock = json.loads((PROTOCOL / "checksums.json").read_text())[task]
    split_file = PROTOCOL / "splits" / f"{task}.json"
    split = json.loads(split_file.read_text())
    digest = sha256(world / "weights.pt")
    if (digest != lock["world_sha256"] or sha256(world / "config.json") != lock["world_config_sha256"]
            or sha256(split_file) != lock["split_sha256"] or split["task"] != task
            or split["weights_sha256"] != digest):
        raise ValueError("Paper split or frozen world model mismatch.")
    path = output / f"{task}-data.bin"
    if path.exists():
        raise FileExistsError(path)
    device = torch.device("cpu" if latents_cache else "cuda")
    wm = None if latents_cache else load_world(world, device)
    inputs = train_data(dataset, wm, digest, device, 3072, latents_cache, 400, split=split)
    z, raw, pool, val, finite, mean, std = (a.cpu() for a in inputs[:7])
    (train, valid, held), layout = inputs[7:]
    if layout != lock["layout_sha256"]:
        raise ValueError("The dataset layout differs from the reference.")
    with h5py.File(dataset, "r") as source:
        offsets, lengths = episode_layout(source)
    held_mask = torch.from_numpy(np.repeat(np.isin(np.arange(len(lengths)), held), lengths))
    if (torch.count_nonzero(z[held_mask]) or not raw[held_mask].isnan().all()
            or held_mask[pool[0]].any() or held_mask[val[0]].any()):
        raise ValueError("A held-out row entered training or validation.")
    # The original value estimator drew the calibration sample first.
    # The K=4 action proposal draws its validation set from a fresh generator.
    rng = np.random.default_rng(3072)
    calibration = _draw_pairs(pool.numpy(), finite.numpy(), rng, 160000)[0]
    val_pool = _starts(offsets, lengths, valid, finite.numpy())
    val_value = _draw_pairs(val_pool, finite.numpy(), rng, 8192)
    for rows, ids in [(calibration, train), (val_value[0], valid), (val[0].numpy(), valid)]:
        assert np.isin(np.searchsorted(offsets, rows, side="right")-1, ids).all()
    compact = z.bfloat16()
    if not torch.equal(z, compact.float()):
        compact = z
    torch.save([compact, raw, pool, val, finite, mean, std], path)
    fixed = output / f"{task}-fixed.pt"
    torch.save({"calibration_train_rows": torch.from_numpy(calibration.copy()),
                "validation": torch.from_numpy(val_value)}, fixed)
    info = dict(**source_action_stats(dataset, train), task=task, data_sha256=sha256(path), fixed_sha256=sha256(fixed),
                split_sha256=sha256(split_file), world_sha256=digest, layout_sha256=layout,
                num_train_starts=pool.size(1), validation_pairs=val.size(1),
                encoded_eval_rows=0, train_episodes=len(train), validation_episodes=len(valid),
                eval_episodes=len(held), storage_dtype=str(compact.dtype))
    (output / f"{task}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(task, info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True, choices=["tworoom","pusht","reacher","cube"])
    for key in ("dataset", "world", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--latents-cache", type=Path)
    torch.set_num_threads(2)
    prepare(**vars(parser.parse_args()))
