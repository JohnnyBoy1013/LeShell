"""Balanced, fixed-shape beam search with one capture per root-history size."""

import math
from typing import NamedTuple

import torch

from .model import HISTORY, STRIDE, temporal_residual
from .world import lewm_step

HORIZON = 5
CANDIDATES = 4


class Node(NamedTuple):
    history: torch.Tensor
    previous: torch.Tensor
    valid: torch.Tensor


def root_node(latent, model):
    return Node(latent.expand(HISTORY, -1), latent.new_zeros(HISTORY - 1, model.action_dim),
                torch.zeros(HISTORY - 1, dtype=torch.bool, device=latent.device))


def unique_mean(model, features, count, rng):
    logits, mu, logs, alpha = model.distribution(features)
    indices = torch.multinomial(logits.softmax(1), count, replacement=True, generator=rng)
    batch = torch.arange(len(features), device=features.device)[:, None]
    slot = torch.arange(count, device=features.device)
    earlier = slot[None, :] < slot[:, None]
    clean = ~((indices[:, :, None] == indices[:, None, :]) & earlier).any(dim=-1)
    epsilon = torch.randn(len(features), count, model.action_dim, device=features.device, generator=rng)
    innovations = (logs[batch, indices].exp() * epsilon).unflatten(-1, (STRIDE, -1))
    delta = temporal_residual(innovations, alpha[batch, indices], inverse=True).flatten(-2)
    return model.clip_block(mu[batch, indices] + torch.where(clean[..., None], 0., delta))


def _terminal_cost(dist, value, latent_dim):
    use_l2 = dist.min() < math.sqrt(latent_dim)
    return torch.where(use_l2, dist, value), use_l2


def _beam(world, model, root, goal, rng, root_history, branches):
    history, previous, valid = (t[None] for t in root)
    tape = history.new_empty(1, 0, model.action_dim)
    for depth in range(1, HORIZON + 1):
        features = model.features(history, previous, valid, goal.expand(len(history), -1))
        proposed = unique_mean(model, features, CANDIDATES, rng).flatten(0, 1)
        pred, past, mask = lewm_step(
            world, history.repeat_interleave(CANDIDATES, 0), previous.repeat_interleave(CANDIDATES, 0),
            valid.repeat_interleave(CANDIDATES, 0), proposed,
            history_size=min(root_history + depth - 1, HISTORY))
        value = model.remaining(model.features(pred, past, mask, goal.expand(len(pred), -1)))
        if depth == HORIZON:
            dist = (pred[:, -1] - goal).norm(dim=-1)
            cost, _ = _terminal_cost(dist, value, model.dim)
            selected = cost.argmin().reshape(1)
        else:
            if depth == 1:
                selected = value.argsort(stable=True)[:branches]
            else:
                ranks = value.reshape(branches, -1).argsort(dim=1, stable=True)[:, :2]
                selected = (ranks + torch.arange(branches, device=goal.device)[:, None]
                            * (len(value) // branches)).flatten()
        tape = torch.cat((tape[selected // CANDIDATES], proposed[selected, None, :]), dim=1)
        history, previous, valid = pred[selected], past[selected], mask[selected]
    return model.raw_actions(tape[0]).reshape(HORIZON * STRIDE, -1)


def predictor_calls(branches):
    return CANDIDATES * (1 + 7 * branches)


@torch.inference_mode()
def balanced_beam(world, model, root, goal, seed, *, root_history=1, branches=4):
    rng = torch.Generator(device=goal.device).manual_seed(seed)
    return _beam(world, model, root, goal, rng, root_history, branches)


class CapturedBeam:
    @torch.inference_mode()
    def __init__(self, world, model, root, goal, root_history, branches=4):
        if root_history not in (1, HISTORY):
            raise ValueError("Capture expects a one-frame or three-frame root.")
        self.root = Node(*(t.clone() for t in root))
        self.goal = goal.clone()
        self.rng = torch.Generator(device=goal.device)
        self.graph = torch.cuda.CUDAGraph()
        self.graph.register_generator_state(self.rng)
        stream = torch.cuda.Stream(device=goal.device)
        stream.wait_stream(torch.cuda.current_stream(goal.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                _beam(world, model, self.root, self.goal, self.rng, root_history, branches)
        torch.cuda.current_stream(goal.device).wait_stream(stream)
        with torch.cuda.graph(self.graph):
            self.actions = _beam(world, model, self.root, self.goal, self.rng, root_history, branches)

    @torch.inference_mode()
    def __call__(self, root, goal, seed):
        for destination, source in zip(self.root, root):
            destination.copy_(source)
        self.goal.copy_(goal)
        self.rng.manual_seed(seed)
        self.graph.replay()
        return self.actions
