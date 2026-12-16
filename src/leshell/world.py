"""Read an official frozen LeWM and roll it forward by one action block."""

import json
from pathlib import Path

import numpy as np
import torch
from hydra.utils import instantiate
from torchvision.transforms import v2

from .model import HISTORY


def sha256(path):
    # Streaming avoids making a second copy of the checkpoint in RAM.
    import hashlib
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


NORMALIZE = v2.Normalize((.485, .456, .406), (.229, .224, .225))


def load_world(directory, device="cuda"):
    directory = Path(directory)
    config = json.loads((directory / "config.json").read_text())
    if config.get("_target_") != "stable_worldmodel.wm.lewm.LeWM":
        raise ValueError("Expected an official LeWM config and state dict.")
    model = instantiate(config)
    model.load_state_dict(torch.load(directory / "weights.pt", map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval().requires_grad_(False)


def encode(model, frames, device):
    pixels = np.ascontiguousarray(np.stack(frames))
    if pixels.shape[1:] != (224, 224, 3) or pixels.dtype != np.uint8:
        raise ValueError("LeWM expects uint8 RGB images at 224 by 224.")
    pixels = torch.from_numpy(pixels).permute(0, 3, 1, 2).to(device, dtype=torch.float32)
    return model.encode({"pixels": NORMALIZE(pixels / 255)[:, None]})["emb"][:, 0]


def lewm_step(world, history, previous, valid, action, *, history_size=None):
    """Constant-size inference path and a mixed-history path for training."""
    if history.shape[1] != HISTORY or previous.shape[1] != HISTORY - 1:
        raise ValueError("Expected three padded latent slots and two action slots.")
    tape = torch.cat((previous, action[:, None]), dim=1)
    if history_size is not None:
        encoded = world.action_encoder(tape[:, -history_size:])
        end = world.predict(history[:, -history_size:], encoded)[:, -1]
    else:
        end = history.new_empty((len(history), history.shape[-1]))
        sizes = valid.sum(1) + 1
        for size in range(1, HISTORY + 1):
            ids = (sizes == size).nonzero().flatten()
            if len(ids):
                encoded = world.action_encoder(tape[ids, -size:])
                end[ids] = world.predict(history[ids, -size:], encoded)[:, -1]
    mask = torch.cat((valid[:, 1:], torch.ones_like(valid[:, :1])), dim=1)
    return torch.cat((history[:, 1:], end[:, None]), dim=1), tape[:, 1:], mask
