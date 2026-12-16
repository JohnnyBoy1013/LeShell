"""Portable checks for the released model, protocol and training objectives."""

import numpy as np
import pytest
import torch

from leshell.beam import _terminal_cost, balanced_beam, predictor_calls, root_node
from leshell.data import first_hit, make_batch, sealed_eval, validate_split
from leshell.model import Planner, temporal_nll, temporal_residual
from leshell.protocol import PROTOCOL, TASKS, SEEDS, OFFSETS, task_spec, checked_json
from leshell.training import objective

def test_external_split_and_sealed_cases():
    split = dict(train_episodes=[0, 3], validation_episodes=[1], eval_episodes=[2])
    train, validation, held_out = validate_split(split, 4)
    assert [train.tolist(), validation.tolist(), held_out.tolist()] == [[0, 3], [1], [2]]
    with pytest.raises(ValueError, match="partition"):
        validate_split(dict(split, eval_episodes=[3]), 4)
    lengths = np.full(4, 30)
    offsets = np.arange(4) * 30
    case = dict(episode=2, start_step=3, row=63, goal_row=88, reset_seed=21)
    assert list(sealed_eval({"42": [case]}, offsets, lengths, held_out, 25, [42], 1)) == [(42, [case])]
    with pytest.raises(ValueError, match="outside"):
        list(sealed_eval({"42": [dict(case, goal_row=87)]}, offsets, lengths, held_out, 25, [42], 1))
    with pytest.raises(ValueError, match="outside"):
        list(sealed_eval({"42": [case, case]}, offsets, lengths, held_out, 25, [42], 2))


@pytest.mark.parametrize(("distance", "use_l2"), [(1.99, True), (2.0, False), (2.01, False)])
def test_terminal_shell(distance, use_l2):
    dist = torch.tensor([distance, 3.0])
    value = torch.tensor([5.0, 1.0])
    cost, selected_l2 = _terminal_cost(dist, value, latent_dim=4)
    assert selected_l2.item() == use_l2
    torch.testing.assert_close(cost, dist if use_l2 else value)


def test_triangular_density():
    rng = torch.Generator().manual_seed(5)
    alpha = torch.randn(3, 4, 2, 10, generator=rng, dtype=torch.float64).tanh()
    means = torch.randn(3, 4, 5, 2, generator=rng, dtype=torch.float64)
    logs = torch.randn(3, 4, 5, 2, generator=rng, dtype=torch.float64).clamp(-3, .7)
    observed = torch.randn(3, 5, 2, generator=rng, dtype=torch.float64)
    row, col = torch.tril_indices(5, 5, offset=-1)
    transform = torch.eye(5, dtype=means.dtype).expand(3, 4, 2, -1, -1).clone()
    transform[..., row, col] = -alpha
    factor = torch.linalg.solve_triangular(transform, torch.diag_embed(logs.transpose(-2, -1).exp()), upper=False)
    density = torch.distributions.MultivariateNormal(means.transpose(-2, -1), scale_tril=factor)
    expected = -density.log_prob(observed[:, None].transpose(-2, -1)).sum(-1)
    got = temporal_nll(means.flatten(-2), logs.flatten(-2), alpha, observed.flatten(-2))
    torch.testing.assert_close(got, expected, rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(temporal_residual(temporal_residual(means, alpha, inverse=True), alpha), means,
                               rtol=1e-11, atol=1e-11)


@pytest.mark.parametrize("task", TASKS)
def test_sealed_cases(task):
    lock, config = task_spec(task)
    split = checked_json(PROTOCOL / "splits" / f"{task}.json", lock["split_sha256"])
    n = sum(len(split[k]) for k in ("train_episodes", "validation_episodes", "eval_episodes"))
    _, _, test = validate_split(split, n)
    held = set(test)
    assert split["weights_sha256"] == lock["world_sha256"]
    assert config["evaluation"]["execute_steps"] == 25
    for h in OFFSETS:
        doc = checked_json(PROTOCOL / "cases" / str(h) / f"{task}.json", lock["cases_sha256"][str(h)])
        assert doc["split_sha256"] == lock["case_split_id"]
        assert set(map(int, doc["cases"])) == set(SEEDS)
        rows = []
        for seed in SEEDS:
            part = doc["cases"][str(seed)]
            assert len(part) == 50
            rows.extend(part)
        assert len({r["row"] for r in rows}) == len(rows)
        assert all(r["episode"] in held and r["goal_row"] == r["row"] + h for r in rows)


def test_hit_is_per_primitive_step_including_zero():
    z = torch.tensor([[0.], [2.], [4.], [3.], [7.], [2.], [3.]])
    pairs = torch.tensor([[0, 1, 2], [5, 5, 6], [1, 1, 1]])
    torch.testing.assert_close(first_hit(z, pairs, .1), torch.log1p(torch.tensor([1., 0., 1.])))
    torch.testing.assert_close(first_hit(z, pairs, 1.), torch.log1p(torch.tensor([1., 0., 0.])))


def test_hindsight_and_separate_gradients():
    torch.manual_seed(53)
    z, actions = torch.randn(40, 6), torch.randn(40, 2)
    pairs = torch.tensor([[0, 8, 10], [15, 23, 25], [1, 2, 3]])
    h, previous, valid, _, block = make_batch(z, actions, pairs)
    torch.testing.assert_close(h[2], z[[0, 5, 10]])
    assert valid.tolist() == [[False, False], [False, True], [True, True]]
    assert previous[0].count_nonzero() == 0
    torch.testing.assert_close(block[0], actions[:5].flatten())
    model = Planner(6, 10)
    for name in ("proposal", "value"):
        model.zero_grad(set_to_none=True)
        cost = objective(model, name, z, actions, pairs, .1)
        assert torch.isfinite(cost)
        cost.backward()
        for key, parameter in model.named_parameters():
            assert (parameter.grad is not None) == key.startswith(name + ".")


class CountingWorld:
    def __init__(self):
        self.calls = []

    def action_encoder(self, tape):
        return tape

    def predict(self, history, encoded):
        self.calls.append(len(history))
        return history


@torch.inference_mode()
def test_default_beam_and_seed():
    torch.manual_seed(17)
    planner = Planner(8, 10).eval()
    root = root_node(torch.zeros(8), planner)
    goal = torch.ones(8)
    world = CountingWorld()
    first = balanced_beam(world, planner, root, goal, seed=19)
    assert world.calls == [4, 16, 32, 32, 32]
    assert sum(world.calls) == predictor_calls(4) == 116
    assert first.shape == (25, 2)
    assert torch.all(first.abs() <= 1.)
    repeated = balanced_beam(world, planner, root, goal, seed=19)
    torch.testing.assert_close(first, repeated, rtol=0, atol=0)


def test_frozen_encoding_preserves_batch_shape_without_held_out_reads(monkeypatch):
    from leshell import data

    rows = np.arange(1, 23, dtype=np.uint8).reshape(-1, 1, 1, 1)
    active = [(1, 3), (4, 9), (16, 17), (19, 22)]
    valid = {i for lo, hi in active for i in range(lo, hi)}
    stored = []
    batches = []

    class GuardedPixels:
        shape = rows.shape
        dtype = rows.dtype

        def __len__(self):
            return len(rows)

        def __getitem__(self, key):
            read = list(range(*key.indices(len(self))))
            assert set(read) <= valid
            stored.extend(read)
            return rows[key]

    def encode_stub(world, frames, device):
        assert not torch.backends.cudnn.enabled
        batches.append(frames.copy())
        return torch.as_tensor(frames.reshape(len(frames), -1)).float() + 1

    monkeypatch.setattr(data, "encode", encode_stub)
    backend = torch.backends.cudnn.enabled
    out = data._encode_active(None, GuardedPixels(), active, torch.device("cpu"), 5)
    assert torch.backends.cudnn.enabled == backend
    assert [len(batch) for batch in batches] == [5, 5, 5, 2]
    assert stored == sorted(valid)
    assert batches[0].ravel().tolist() == [0, 2, 3, 0, 5]
    assert out[:, 0].tolist() == [i+2 if i in valid else 0 for i in range(len(rows))]
