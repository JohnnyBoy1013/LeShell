"""The joint five-action proposal and goal-conditioned remaining-step estimator."""

import math

import torch
from torch import nn

STRIDE = 5
HISTORY = 3
MODES = 4


class ResidualValue(nn.Module):
    def __init__(self, features, width=384):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(features, width), nn.LayerNorm(width), nn.SiLU())
        self.blocks = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width))
            for _ in range(2)
        )
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))

    def forward(self, features):
        hidden = self.input(features)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        return self.output(hidden)


class ParallelCholeskyProposal(nn.Module):
    def __init__(self, latent_dim, action_dim, width=192, *, modes=MODES):
        super().__init__()
        self.modes = modes
        self.latent_dim = latent_dim
        self.action_dim = action_dim
        self.primitive_dim = action_dim // STRIDE
        self.observation = nn.Linear(latent_dim + action_dim + 1, width)
        self.step_queries = nn.Parameter(torch.randn(1, STRIDE, width) * .02)
        self.positions = nn.Parameter(torch.randn(1, 4 + STRIDE, width) * .02)
        layer = nn.TransformerEncoderLayer(width, 6, dim_feedforward=2 * width, dropout=0.,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.sequence = nn.TransformerEncoder(layer, 3, enable_nested_tensor=False)
        mask = torch.zeros((4 + STRIDE, 4 + STRIDE), dtype=torch.bool)
        mask[:4, 4:] = True
        self.register_buffer("attention_mask", mask, persistent=False)
        self.step_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.modes * 2 * self.primitive_dim))
        self.mode_head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.modes))
        self.tril_head = nn.Linear(width, self.modes * self.primitive_dim * (STRIDE * (STRIDE - 1) // 2))
        nn.init.zeros_(self.tril_head.weight)
        nn.init.zeros_(self.tril_head.bias)

    def forward(self, features):
        batch = len(features)
        latent, previous, valid = features.split((4 * self.latent_dim, 2 * self.action_dim, 2), dim=-1)
        latent = latent.reshape(batch, 4, self.latent_dim)
        states = torch.cat((latent[:, 2:], latent[:, :2]), dim=1)
        previous = previous.reshape(batch, 2, self.action_dim)
        controls = torch.cat((previous, torch.zeros_like(previous)), dim=1)
        available = torch.cat((valid, torch.ones_like(valid)), dim=1)
        observations = self.observation(torch.cat((states, controls, available[..., None]), dim=-1))
        tokens = torch.cat((observations, self.step_queries.expand(batch, -1, -1)), dim=1) + self.positions
        query_mask = torch.zeros((batch, STRIDE), dtype=torch.bool, device=features.device)
        mask = torch.cat((~available.bool(), query_mask), dim=1)
        steps = self.sequence(tokens, mask=self.attention_mask, src_key_padding_mask=mask, is_causal=False)[:, 4:]
        pooled = steps.mean(dim=1)
        logits = self.mode_head(pooled).float()
        step_params = self.step_head(steps).float().reshape(batch, STRIDE, self.modes, 2, self.primitive_dim)
        params = step_params.permute(0, 2, 1, 3, 4)
        means = params[..., 0, :].reshape(batch, self.modes, self.action_dim)
        logs = params[..., 1, :].reshape(batch, self.modes, self.action_dim).clamp(-3., .7)
        alpha = 1.5 * self.tril_head(pooled).float().reshape(batch, self.modes, self.primitive_dim, -1).tanh()
        return logits, means, logs, alpha


def temporal_residual(residual, alpha, *, inverse=False):
    """Apply or invert a unit lower-triangular whitening transform."""
    source = residual.unbind(-2)
    coefficients = alpha.unbind(-1)
    output = []
    offset = 0
    for t, current in enumerate(source):
        for j in range(t):
            current = torch.addcmul(current, coefficients[offset + j],
                                    output[j] if inverse else source[j],
                                    value=1 if inverse else -1)
        output.append(current)
        offset += t
    return torch.stack(output, dim=-2)


def temporal_nll(mu, logs, alpha, action):
    residual = (action[:, None] - mu).unflatten(-1, (STRIDE, -1))
    whitened = temporal_residual(residual, alpha).flatten(-2) * (-logs).exp()
    return (.5 * whitened.square() + logs + .5 * math.log(2 * math.pi)).sum(-1)


class Planner(nn.Module):
    def __init__(self, latent_dim, action_dim):
        super().__init__()
        if action_dim <= 0 or action_dim % STRIDE:
            raise ValueError("The action dimension must describe five controls.")
        self.dim = latent_dim
        self.action_dim = action_dim
        self.proposal = ParallelCholeskyProposal(latent_dim, action_dim)
        self.value = ResidualValue(4 * latent_dim + 2 * action_dim + 2)
        self.register_buffer("center", torch.zeros(latent_dim))
        self.register_buffer("scale", torch.ones(latent_dim))
        self.register_buffer("action_mean", torch.zeros(action_dim))
        self.register_buffer("action_std", torch.ones(action_dim))

    def features(self, h, previous, valid, goal):
        last = h[:, -1]
        earlier = ((h[:, :-1] - last[:, None]) / self.scale).flatten(1)
        return torch.cat(((last - self.center) / self.scale, (goal - last) / self.scale, earlier,
                          previous.flatten(1), valid.float()), dim=1)

    def distribution(self, features):
        return self.proposal(features)

    def value_log(self, features):
        return self.value(features).float().squeeze(-1)

    def remaining(self, features):
        return self.value_log(features).clamp(0, 5).expm1()

    def proposal_loss(self, features, action):
        logits, mu, logs, alpha = self.distribution(features)
        joint = logits.log_softmax(1) - temporal_nll(mu, logs, alpha, action)
        return -joint.logsumexp(dim=1).mean() / self.action_dim

    def raw_actions(self, normalized):
        return (normalized * self.action_std + self.action_mean).clamp(-1, 1)

    def clip_block(self, normalized):
        return (self.raw_actions(normalized) - self.action_mean) / self.action_std


def load_planner(path, device="cpu"):
    package = torch.load(path, map_location="cpu", weights_only=True)
    config = package["config"]
    if config["K"] != MODES:
        raise ValueError("Expected a four-component LeShell checkpoint.")
    planner = Planner(config["latent_dim"], config["action_dim"])
    planner.load_state_dict(package["state_dict"], strict=True)
    return planner.to(device).eval(), config, package["eval_episodes"]
