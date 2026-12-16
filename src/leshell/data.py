"""Episode partitioning, row-level cache access, and fresh hindsight samples."""

import hashlib
import json
from pathlib import Path

import h5py
import hdf5plugin  # Registers the HDF5 compression filters used by the released datasets.
import numpy as np
import torch

from .model import HISTORY, STRIDE
from .world import encode

SPLIT_KEYS = ("train_episodes", "validation_episodes", "eval_episodes")


def episode_split(count, seed=3072):
    order = np.random.default_rng(seed).permutation(count)
    n_test = round(count * .2)
    n_train = round((count - n_test) * .9)
    test = np.sort(order[:n_test])
    train = np.sort(order[n_test:n_test + n_train])
    validation = np.sort(order[n_test + n_train:])
    return train, validation, test


def validate_split(manifest, count):
    partitions = []
    for key in SPLIT_KEYS:
        ids = manifest.get(key)
        if not isinstance(ids, list) or not ids or any(type(i) is not int for i in ids):
            raise ValueError(f"{key} must be a nonempty list of integer episode IDs.")
        partitions.append(np.asarray(ids, dtype=np.int64))
    joined = np.concatenate(partitions)
    if len(joined) != count or not np.array_equal(np.sort(joined), np.arange(count)):
        raise ValueError("The train, validation, and evaluation episodes must partition the dataset.")
    return tuple(partitions)


def episode_layout(source):
    offsets = np.asarray(source["ep_offset"], dtype=np.int64)
    lengths = np.asarray(source["ep_len"], dtype=np.int64)
    expected = np.cumsum(np.r_[0, lengths[:-1]])
    if lengths.ndim != 1 or not len(lengths) or np.any(lengths < 1) or not np.array_equal(offsets, expected):
        raise ValueError("Expected positive-length episodes stored in contiguous row order.")
    field = "episode_idx" if "episode_idx" in source else "ep_idx"
    if not np.array_equal(source[field][offsets], np.arange(len(offsets))):
        raise ValueError("Dataset episode IDs must match the layout indices.")
    return offsets, lengths


def layout_sha256(lengths):
    return hashlib.sha256(np.asarray(lengths, dtype="<i8").tobytes()).hexdigest()


def _ranges(offsets, lengths, episodes):
    begin = end = None
    for episode in sorted(episodes):
        start = int(offsets[episode])
        if end is not None and start != end:
            yield begin, end
            begin = None
        if begin is None:
            begin = start
        end = start + int(lengths[episode])
    if begin is not None:
        yield begin, end


def _starts(offsets, lengths, episodes, finite):
    sizes = np.maximum(lengths[episodes] - STRIDE, 0)
    rows = np.concatenate([off + np.arange(size) for off, size in zip(offsets[episodes], sizes)])
    owners = np.repeat(episodes, sizes)
    keep = finite[rows + STRIDE] == finite[rows]
    rows, owners = rows[keep], owners[keep]
    return np.stack((rows, offsets[owners], offsets[owners] + lengths[owners]))


def _fixed_validation(pool, finite, seed, count=8192):
    return _draw_pairs(pool, finite, np.random.default_rng(seed), count)


def _draw_pairs(pool, finite, rng, count):
    ids = rng.choice(pool.shape[1], min(count, pool.shape[1]), replace=False)
    start, first, end = pool[:, ids]
    blocks = (end - 1 - start) // STRIDE
    high = np.where(rng.random(len(ids)) < .65, np.minimum(blocks, 6), blocks)
    goal = start + STRIDE * rng.integers(1, high + 1)
    hist = np.minimum(rng.integers(1, HISTORY + 1, size=len(ids)), (start - first) // STRIDE + 1)
    hist = np.where(finite[start] == finite[start - (hist - 1) * STRIDE], hist, 1)
    return np.stack((start, goal, hist))


def _rgb_batches(pixels, active, batch_size):
    """Preserve reference row alignment without fetching held-out RGB frames."""
    if batch_size <= 0:
        raise ValueError("Expected a positive batch size.")
    block = None
    for start, stop in active:
        while start < stop:
            base = start // batch_size * batch_size
            if base != block:
                if block is not None:
                    yield block, frames, spans
                block = base
                size = min(batch_size, len(pixels) - block)
                frames = np.zeros((size, *pixels.shape[1:]), dtype=pixels.dtype)
                spans = []
            end = min(stop, block + batch_size)
            frames[start-block:end-block] = pixels[start:end]
            spans.append((start, end))
            start = end
    if block is not None:
        yield block, frames, spans


def _encode_active(world, pixels, active, device, batch_size):
    # BF16 kernels can change with both the backend and batch shape. Preserve
    # the original final short batch, too. No features are kept for padding.
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    z = None
    done = 0
    with (torch.backends.cudnn.flags(enabled=False), torch.inference_mode(),
          torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_bf16)):
        for base, frames, spans in _rgb_batches(pixels, active, batch_size):
            emb = encode(world, frames, device)
            if not torch.isfinite(emb).all():
                raise ValueError("Nonfinite encoder output.")
            if z is None:
                z = torch.zeros((len(pixels), emb.shape[-1]), device=device)
            prev = done
            for lo, hi in spans:
                z[lo:hi] = emb[lo-base:hi-base]
                done += hi - lo
            if done // 100000 != prev // 100000:
                print(f"Encoded {done:,} rows", flush=True)
    if z is None:
        raise ValueError("Empty training and validation split.")
    return z


def train_data(dataset, world, world_sha256, device, split_seed, cache, encode_batch, *, split=None):
    with h5py.File(dataset, "r") as source:
        offsets, lengths = episode_layout(source)
        train, validation, test = (episode_split(len(lengths), split_seed) if split is None
                                   else validate_split(split, len(lengths)))
        active = list(_ranges(offsets, lengths, np.r_[train, validation]))
        size = int(lengths.sum())
        actions = np.full(source["action"].shape, np.nan, dtype=np.float32)
        for start, end in active:
            actions[start:end] = source["action"][start:end]
        train_rows = np.repeat(np.isin(np.arange(len(lengths)), train), lengths)
        finite = np.r_[0, np.cumsum(~np.isfinite(actions).all(1))]
        actual = actions[train_rows & np.isfinite(actions).all(1)].astype(np.float64)
        mean, std = actual.mean(0), actual.std(0).clip(min=1e-6)
        pool = _starts(offsets, lengths, train, finite)
        val = _fixed_validation(_starts(offsets, lengths, validation, finite), finite, split_seed)
        if cache is not None:
            path = Path(cache)
            meta = json.loads((path.parent / "encoding.json").read_text())
            if (meta["weights_sha256"] != world_sha256 or meta["encoded_rows"] != size or
                    meta["dataset_basename"] != Path(dataset).name):
                raise ValueError("Latent cache does not match the dataset or the frozen checkpoint.")
            mmap = np.load(path, mmap_mode="r")
            if mmap.shape != (size, meta["latent_dimensions"]):
                raise ValueError("Invalid row-aligned latent cache.")
            z = torch.zeros(mmap.shape, device=device)
            for start, end in active:
                for lo in range(start, end, 32768):
                    hi = min(lo + 32768, end)
                    saved = np.array(mmap[lo:hi])
                    if not np.isfinite(saved).all():
                        raise ValueError("Nonfinite cached latents in the training or validation split.")
                    z[lo:hi] = torch.from_numpy(saved).to(device)
        else:
            pixels = source["pixels"]
            if len(pixels) != size:
                raise ValueError("RGB rows and episode metadata disagree.")
            z = _encode_active(world, pixels, active, device, encode_batch)
    def tensor(x):
        return torch.as_tensor(x, device=device)
    return (z, tensor(actions), tensor(pool), tensor(val), tensor(finite),
            tensor(mean).float(), tensor(std).float(), (train, validation, test), layout_sha256(lengths))


def sample_hindsight(pool, finite, batch_size, rng):
    ids = torch.randint(pool.shape[1], (batch_size,), device=pool.device, generator=rng)
    start, first, end = pool[:, ids]
    blocks = (end - 1 - start) // STRIDE
    short = torch.rand(batch_size, device=pool.device, generator=rng) < .65
    limit = torch.where(short, blocks.clamp_max(6), blocks)
    distance = 1 + (torch.rand(batch_size, device=pool.device, generator=rng) * limit).long()
    hist = torch.randint(1, HISTORY + 1, (batch_size,), device=pool.device, generator=rng)
    hist = torch.minimum(hist, (start - first) // STRIDE + 1)
    same = finite[start] == finite[start - (hist - 1) * STRIDE]
    return torch.stack((start, start + STRIDE * distance, torch.where(same, hist, 1)))


def make_batch(z, actions, pairs):
    start, goal, hist = pairs
    relative = torch.arange(1 - HISTORY, 1, device=z.device)
    rows = start[:, None] + STRIDE * torch.maximum(relative, 1 - hist[:, None])
    valid = relative[:-1] >= (1 - hist[:, None])
    controls = torch.arange(STRIDE, device=z.device)
    previous = actions[rows[:, :-1, None] + controls].flatten(2)
    previous = torch.where(valid[..., None], previous, 0)
    block = actions[start[:, None] + controls].flatten(1)
    return z[rows], previous, valid, z[goal], block


@torch.no_grad()
def first_hit(z, pairs, tolerance):
    output = []
    for group in pairs.split(512, dim=1):
        start, goal, _ = group
        span = goal - start
        step = torch.arange(int(span.max()) + 1, device=z.device)
        rows = torch.minimum(start[:, None] + step, goal[:, None])
        reached = ((z[rows] - z[goal, None]).norm(dim=-1) <= tolerance) & (step <= span[:, None])
        output.append(reached.int().argmax(1).float().log1p())
    return torch.cat(output)


def sample_eval(offsets, lengths, episodes, goal_offset, seeds, num_eval):
    episodes = np.asarray(episodes, dtype=np.int64)
    sizes = np.maximum(lengths[episodes] - goal_offset, 0)
    limits = sizes.cumsum()
    if not len(limits) or limits[-1] < len(seeds) * num_eval:
        raise ValueError("Not enough distinct held-out start/goal windows.")
    seen = set()
    for seed in seeds:
        rng = np.random.default_rng(seed)
        cases = []
        while len(cases) < num_eval:
            index = int(rng.integers(limits[-1]))
            if index in seen:
                continue
            seen.add(index)
            bucket = int(np.searchsorted(limits, index, side="right"))
            episode = int(episodes[bucket])
            step = index - (int(limits[bucket - 1]) if bucket else 0)
            cases.append(dict(episode=episode, start_step=step, row=int(offsets[episode]) + step,
                              reset_seed=int(rng.integers(1, 2**30))))
        yield int(seed), sorted(cases, key=lambda case: case["row"])


def sealed_eval(cases, offsets, lengths, episodes, goal_offset, seeds, num_eval):
    allowed = set(episodes)
    seen = set()
    fields = ("episode", "start_step", "row", "goal_row", "reset_seed")
    for seed in seeds:
        selected = cases.get(str(seed), [])
        if len(selected) < num_eval:
            raise ValueError(f"The sealed evaluation has fewer than {num_eval} cases for seed {seed}.")
        rows = []
        for case in selected[:num_eval]:
            values = [case.get(key) for key in fields]
            if any(type(value) is not int for value in values):
                raise ValueError("Sealed evaluation cases must contain integer row and seed fields.")
            episode, step, row, goal, reset = values
            if (episode not in allowed or not 0 <= step < lengths[episode] - goal_offset
                    or row != offsets[episode] + step or goal != row + goal_offset
                    or reset < 0 or row in seen):
                raise ValueError("A sealed case is duplicated or is outside the held-out split or horizon.")
            seen.add(row)
            rows.append(dict(zip(fields, values, strict=True)))
        yield seed, rows


def source_action_stats(dataset, train):
    """Use the HDF5 storage precision before computing the value/policy statistics."""
    with h5py.File(dataset, "r") as source:
        offsets, lengths = episode_layout(source)
        a = np.concatenate([source["action"][lo:hi] for lo, hi in _ranges(offsets, lengths, train)])
    active = a[np.isfinite(a).all(1)].astype(np.float64)
    return dict(action_mean=active.mean(0).tolist(), action_std=active.std(0).clip(min=1e-6).tolist())
