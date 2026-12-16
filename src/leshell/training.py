"""Fit two independent heads over cached frozen LeWM features."""
from pathlib import Path
import hashlib
import json
import math
import time

import torch
from torch import nn

from .data import first_hit, make_batch, sample_hindsight
from .model import MODES, STRIDE, ParallelCholeskyProposal, Planner, ResidualValue
from .world import load_world, sha256

SEEDS = {"proposal": 3073, "value": 3072}
STEPS = 12_500
BATCH = 1_024
INTERVAL = math.ceil(160_000 / BATCH)


def state_hash(module):
    digest = hashlib.sha256()
    for key, tensor in sorted(module.state_dict().items()):
        digest.update(key.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def initialize(world_path, dim, action_dim):
    """Recreate the two CPU initialization streams without a learned planner."""
    torch.manual_seed(SEEDS["value"])
    # The original value training initialized LeWM, a 16-component proposal
    # and a temporary scalar head before constructing the residual MLP.
    # Reproduce that RNG position only. Neither discarded head is optimized.
    load_world(world_path, "cpu")
    ParallelCholeskyProposal(dim, action_dim, modes=16)
    n = 4 * dim + 2 * action_dim + 2
    nn.Sequential(nn.Linear(n, 320), nn.LayerNorm(320), nn.SiLU(),
                  nn.Linear(320, 320), nn.SiLU(), nn.Linear(320, 1))
    value = ResidualValue(n)
    torch.manual_seed(SEEDS["proposal"])
    model = Planner(dim, action_dim)
    model.value = value
    return model


@torch.no_grad()
def normalize(model, z, starts, info):
    moments = z.new_zeros((2, z.shape[-1]), dtype=torch.float64)
    for rows in starts.split(32768):
        points = z[rows].double()
        moments += torch.stack((points.sum(0), points.square().sum(0)))
    center = moments[0] / len(starts)
    variance = (moments[1] - len(starts) * center.square()) / (len(starts) - 1)
    model.center.copy_(center)
    model.scale.copy_(variance.clamp_min(0).sqrt().clamp_min(.02))
    model.action_mean.copy_(z.new_tensor(info["action_mean"]).repeat(STRIDE))
    model.action_std.copy_(z.new_tensor(info["action_std"]).repeat(STRIDE))


def objective(model, name, z, actions, pairs, delta):
    history, previous, mask, goal, recorded = make_batch(z, actions, pairs)
    features = model.features(history, previous, mask, goal)
    if name == "proposal":
        return model.proposal_loss(features, recorded)
    target = first_hit(z, pairs, delta)
    return (model.value_log(features) - target).square().mean()


@torch.no_grad()
def validate(model, name, z, actions, pairs, delta):
    model.eval()
    dtype = torch.float64 if name == "proposal" else torch.float32
    total = z.new_zeros((), dtype=dtype)
    for part in pairs.split(BATCH, dim=1):
        total += part.shape[1] * objective(model, name, z, actions, part, delta).to(dtype)
    return (total / pairs.shape[1]).item()


def fit_head(model, name, z, actions, pool, finite, validation, delta, steps, output):
    net = getattr(model, name)
    model.eval().requires_grad_(False)
    net.requires_grad_(True)
    rng = torch.Generator(device=z.device).manual_seed(SEEDS[name])
    optimizer = torch.optim.AdamW(net.parameters(), lr=5e-4, fused=True)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS, eta_min=3e-5)
    initial = state_hash(net)
    best_loss, best_step, best_weights = math.inf, 0, None
    previous = 0
    start = time.monotonic()
    with (output / f"{name}.jsonl").open("x", encoding="utf8") as log:
        for step in [*range(INTERVAL, steps, INTERVAL), steps]:
            net.train()
            running = z.new_zeros(())
            for _ in range(previous, step):
                pairs = sample_hindsight(pool, finite, BATCH, rng)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    loss = objective(model, name, z, actions, pairs, delta)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 2.)
                optimizer.step()
                scheduler.step()
                running += loss.detach()
            val = validate(model, name, z, actions, validation, delta)
            train = (running / (step - previous)).item()
            if not math.isfinite(val) or not math.isfinite(train):
                raise FloatingPointError(f"Nonfinite {name} loss at update {step}")
            if val < best_loss:
                best_loss, best_step = val, step
                best_weights = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            record = dict(update=step, window_start=previous+1, train=train, validation=val,
                          best_step=best_step, lr=scheduler.get_last_lr()[0])
            log.write(json.dumps(record, allow_nan=False) + "\n")
            log.flush()
            print(name, step, train, val, best_step, round(time.monotonic()-start, 2), flush=True)
            previous = step
    net.load_state_dict(best_weights)
    measured = validate(model, name, z, actions, validation, delta)
    if abs(measured - best_loss) > 1e-6:
        raise RuntimeError(f"Validation of restored {name} weights failed")
    return dict(seed=SEEDS[name], selected=best_step, best_validation=best_loss,
                initial_hash=initial, selected_hash=state_hash(net), updates=steps)


def fit(task, inputs, world, output, protocol, steps=STEPS):
    inputs, world, output = Path(inputs), Path(world), Path(output)
    if not 1 <= steps <= STEPS:
        raise ValueError("Use between 1 and 12,500 updates.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Training requires a CUDA GPU supporting bfloat16.")
    info = json.loads((inputs / f"{task}.json").read_text())
    split_path = protocol / "splits" / f"{task}.json"
    split = json.loads(split_path.read_text())
    lock = json.loads((protocol / "checksums.json").read_text())[task]
    data_path, fixed_path = (inputs / f"{task}-{key}" for key in ("data.bin", "fixed.pt"))
    if not (task == info["task"] == split["task"] and info["encoded_eval_rows"] == 0
            and sha256(split_path) == info["split_sha256"] == lock["split_sha256"]
            and sha256(world / "weights.pt") == info["world_sha256"] == lock["world_sha256"]
            and sha256(world / "config.json") == lock["world_config_sha256"]
            and info["layout_sha256"] == lock["layout_sha256"]
            and sha256(data_path) == info["data_sha256"] and sha256(fixed_path) == info["fixed_sha256"]):
        raise ValueError("Prepared data, split or frozen world model mismatch.")
    output.mkdir(parents=True, exist_ok=False)
    z, raw, pool, val_p, finite, mean, std = torch.load(data_path, map_location="cpu", weights_only=True)
    fixed = torch.load(fixed_path, map_location="cpu", weights_only=True)
    z = z.cuda().float()
    raw, pool, val_p, finite = (item.cuda() for item in (raw, pool, val_p, finite))
    val_v = fixed["validation"].cuda()
    if val_v.shape != val_p.shape or val_p.shape != (3,8192):
        raise ValueError("Expected two fixed validation sets of 8,192 pairs.")
    model = initialize(world, z.shape[-1], raw.shape[1] * STRIDE).cuda()
    normalize(model, z, pool[0], info)
    rows = fixed["calibration_train_rows"].cuda()
    delta = .2 * (z[rows + STRIDE] - z[rows]).norm(dim=-1).median().item()
    print(task, torch.cuda.get_device_name(), torch.__version__, "delta", delta, flush=True)
    # K4 normalized actions after casting to float32. The value head and
    # evaluation use statistics computed before the source precision cast.
    u = raw.shape[1]
    val_actions = (raw - model.action_mean[:u]) / model.action_std[:u]
    prop_actions = (raw - mean.cuda()) / std.cuda()
    runs = {}
    for name, actions, val in (("value", val_actions, val_v), ("proposal", prop_actions, val_p)):
        runs[name] = fit_head(model, name, z, actions, pool, finite, val, delta, steps, output)
    cfg = dict(task=task, latent_dim=model.dim, action_dim=model.action_dim, K=MODES, lambda_cons=0.,
               train_episodes=split["train_episodes"], validation_episodes=split["validation_episodes"],
               world_sha256=info["world_sha256"], split_sha256=info["split_sha256"],
               layout_sha256=info["layout_sha256"], split_source="file",
               batch_size=BATCH, updates=steps, value_neighborhood_l2=delta,
               train_seeds=SEEDS, selected_updates={k:v["selected"] for k,v in runs.items()},
               validation_action_nll=runs["proposal"]["best_validation"],
               validation_value_log_mse=runs["value"]["best_validation"])
    path = output / "planner.pt"
    torch.save(dict(config=cfg, state_dict=model.cpu().state_dict(),
                    eval_episodes=split["eval_episodes"]), path)
    report = dict(task=task, runs=runs, inputs=info, delta=delta, planner_sha256=sha256(path),
                  gpu=torch.cuda.get_device_name(), torch=str(torch.__version__))
    (output / "fit.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(task, "finished", cfg["selected_updates"], flush=True)
