#!/usr/bin/env python3
"""Evaluate LeShell on the sealed image-goal cases."""

import argparse
from collections import deque
from contextlib import closing
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import stable_worldmodel as swm
import torch

from leshell.beam import CapturedBeam, Node, balanced_beam, predictor_calls, root_node
from leshell.protocol import OFFSETS, SEEDS, batches, dataset_spec
from leshell.model import STRIDE, load_planner
from leshell.world import encode, load_world, sha256


class SeededWorld(swm.World):
    def reset(self, seed=None, options=None):
        return super().reset(seed=[self.case_seed], options=options)


class Endpoints:
    """Read only the reset and goal rows consumed by World.evaluate."""

    def __init__(self, dataset):
        self.dataset = dataset
        self.column_names = dataset.column_names

    @lru_cache(maxsize=300)
    def get(self, episode, start, goal):
        a = self.dataset.load_chunk([episode], [start], [start + 1])[0]
        b = self.dataset.load_chunk([episode], [goal], [goal + 1])[0]
        return {key: torch.cat((value, b[key])) for key, value in a.items() if torch.is_tensor(value)}

    def load_chunk(self, episodes, starts, ends):
        return [self.get(int(e), int(s), int(t) - 1).copy() for e, s, t in zip(episodes, starts, ends)]


class PlannerPolicy(swm.policy.BasePolicy):
    def __init__(self, world, planner, branches, execute_steps, eager):
        super().__init__()
        self.predictor, self.planner = world, planner
        self.branches, self.execute_steps, self.eager = branches, execute_steps, eager
        self.device = planner.center.device
        self.graphs = {}

    def prepare(self):
        warm = np.zeros((4, 224, 224, 3), dtype=np.uint8)
        warm[1, 40:] = 63
        warm[2, 80:] = 127
        warm[3, 120:] = 191
        latents = encode(self.predictor, warm, self.device)
        last, goal = latents[2], latents[3]
        prior = (.05 - self.planner.action_mean) / self.planner.action_std
        roots = {1: root_node(last, self.planner),
                 3: Node(latents[:3], prior.expand(2, -1),
                         torch.ones(2, dtype=torch.bool, device=self.device))}
        for size, root in roots.items():
            if not self.eager:
                self.graphs[size] = CapturedBeam(self.predictor, self.planner, root, goal, size, self.branches)
            for seed in range(9001, 9006):
                tape = balanced_beam(self.predictor, self.planner, root, goal, seed,
                                     root_history=size, branches=self.branches)
                if not self.eager:
                    tape_graph = self.graphs[size](root, goal, seed)
                    torch.testing.assert_close(tape_graph, tape, rtol=1e-6, atol=1e-6)
        torch.cuda.synchronize()

    def set_env(self, env):
        super().set_env(env)
        self.steps = 0
        self.goal = None
        self.pending = deque()
        self.pixels = deque(maxlen=2)
        self.executed = deque(maxlen=2 * STRIDE)
        self.plans = []
        self.seconds = []

    def get_action(self, info, **kwargs):
        if self.world.terminateds[0] or self.world.truncateds[0]:
            return np.full(self.env.action_space.shape, np.nan, dtype=np.float32)
        if self.steps % self.execute_steps in (self.execute_steps - 2 * STRIDE, self.execute_steps - STRIDE):
            self.pixels.append(info["pixels"][0, -1].copy())
        if not self.pending:
            torch.cuda.synchronize()
            begin = perf_counter()
            current = info["pixels"][0, -1:]
            seed = self.world.case_seed + 1000003 * len(self.seconds)
            if self.goal is None:
                latent = encode(self.predictor, np.concatenate((current, info["goal"][0, -1:])), self.device)
                self.goal = latent[1]
                root, size = root_node(latent[0], self.planner), 1
            else:
                assert len(self.pixels) == 2 and len(self.executed) == 2 * STRIDE
                latent = encode(self.predictor, np.concatenate((np.stack(self.pixels), current)), self.device)
                previous = torch.as_tensor(np.stack(self.executed), device=self.device).reshape(2, -1)
                previous = (previous - self.planner.action_mean) / self.planner.action_std
                root = Node(latent, previous, torch.ones(2, dtype=torch.bool, device=self.device))
                size = 3
            if self.eager:
                tape = balanced_beam(self.predictor, self.planner, root, self.goal, seed,
                                     root_history=size, branches=self.branches)
            else:
                tape = self.graphs[size](root, self.goal, seed)
            plan = tape.tolist()
            self.pending.extend(plan[:self.execute_steps])
            action = np.asarray([self.pending.popleft()], dtype=np.float32)
            torch.cuda.synchronize()
            self.seconds.append(perf_counter() - begin)
            self.plans.append(plan)
        else:
            action = np.asarray([self.pending.popleft()], dtype=np.float32)
        self.executed.append(action[0].copy())
        self.steps += 1
        return action


def evaluate_case(world, policy, dataset, item, offset, budget, callables):
    world.case_seed = item["reset_seed"]
    policy.world = world
    world.set_policy(policy)
    metric = world.evaluate(dataset=dataset, episodes_idx=[item["episode"]],
                            start_steps=[item["start_step"]], goal_offset=offset,
                            eval_budget=budget, callables=callables)
    success = bool(metric["episode_successes"][0])
    assert 0 < policy.steps <= budget and len(policy.plans) == (policy.steps + 24) // 25
    if not success and policy.steps != budget:
        raise RuntimeError("An unsuccessful episode ended before its budget.")
    return dict(**item, steps=policy.steps, success=success,
                one_shot_success=success and policy.steps <= policy.execute_steps,
                strict_success=success and policy.steps <= offset,
                decisions=len(policy.plans),
                action_sha256=hashlib.sha256(json.dumps(policy.plans).encode()).hexdigest())


def endpoint_dataset(dataset, settings):
    fields = {"pixels"}
    for setup in settings["callables"]:
        fields.update(value["value"].removeprefix("goal_") for value in setup["args"].values()
                      if value.get("in_dataset", True))
    return Endpoints(swm.data.HDF5Dataset(path=str(dataset), keys_to_load=sorted(fields)))


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("planner", "dataset", "world", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS), choices=SEEDS)
    parser.add_argument("--num-eval", type=int, default=50, choices=range(1, 51))
    parser.add_argument("--offsets", type=int, nargs="+", choices=OFFSETS, default=list(OFFSETS))
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or len(set(args.offsets)) != len(args.offsets):
        parser.error("Choose distinct seeds and offsets.")
    torch.set_num_threads(2)
    torch.manual_seed(3072)
    planner, provenance, held = load_planner(args.planner, "cuda")
    planner.requires_grad_(False)
    task = provenance["task"]
    lock, config, split, offsets, lengths = dataset_spec(task, args.dataset)
    if (sha256(args.world / "weights.pt") != lock["world_sha256"]
            or sha256(args.world / "config.json") != lock["world_config_sha256"]
            or any(provenance[k] != lock[k] for k in ("world_sha256","layout_sha256","split_sha256"))
            or held != split["eval_episodes"]
            or any(provenance[k] != split[k] for k in ("train_episodes","validation_episodes"))):
        raise ValueError("Checkpoint, dataset, frozen model or episode split mismatch.")
    settings = config["evaluation"]
    predictor = load_world(args.world, "cuda")
    dataset = endpoint_dataset(args.dataset, settings)
    world_cfg = dict(config["world"])
    if world_cfg.pop("frame_skip") != 1 or world_cfg.pop("history_size") != 1:
        raise ValueError("Evaluation requires a single-frame environment.")
    policy = PlannerPolicy(predictor, planner, 4, settings["execute_steps"], args.eager)
    policy.prepare()
    common = dict(task=task, planner_sha256=sha256(args.planner), world_sha256=lock["world_sha256"],
                  split_sha256=lock["split_sha256"], layout_sha256=lock["layout_sha256"],
                  cuda_graph=not args.eager, K=4, branches=4, width=2, horizon=5, stride=STRIDE,
                  execute_steps=settings["execute_steps"], predictor_calls_per_plan=predictor_calls(4),
                  num_eval=args.num_eval, device=torch.cuda.get_device_name())
    for h in args.offsets:
        out = args.output / str(h)
        out.mkdir(parents=True, exist_ok=True)
        for seed, cases in batches(task, h, split, offsets, lengths, args.seeds, args.num_eval):
            filename = out / f"{seed}.json"
            expected = dict(common, seed=seed, goal_offset=h, eval_budget=2*h,
                            cases_sha256=lock["cases_sha256"][str(h)])
            if filename.is_file():
                record = json.loads(filename.read_text())
                rows = record["rows"]
                if (record["protocol"] != expected or len(rows) != len(cases)
                        or any(any(row[k] != v for k,v in case.items()) for row,case in zip(rows, cases))):
                    raise ValueError(f"Conflicting output file at {filename}")
            else:
                with closing(SeededWorld(image_shape=(settings["image_size"],) * 2, num_envs=1,
                                         max_episode_steps=4*h, **world_cfg)) as world:
                    rows = [evaluate_case(world, policy, dataset, item, h, 2*h, settings["callables"])
                            for item in cases]
                tmp = filename.with_suffix(".partial")
                tmp.write_text(json.dumps(dict(protocol=expected, rows=rows), indent=2, allow_nan=False)+"\n")
                tmp.replace(filename)
            print(task, h, seed, sum(row["success"] for row in rows), "/", len(rows), flush=True)


if __name__ == "__main__":
    main()
