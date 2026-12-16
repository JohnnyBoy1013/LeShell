"""Train the LeShell proposal and remaining-step estimator from scratch."""
import argparse
from pathlib import Path

import torch
from leshell.training import fit, STEPS

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", required=True, choices=["tworoom", "pusht", "reacher", "cube"])
    for key in ("inputs", "world", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--steps", type=int, default=STEPS, help="Use a smaller limit for a smoke test.")
    torch.set_num_threads(2)
    fit(**vars(p.parse_args()), protocol=Path(__file__).resolve().parents[1] / "protocol")
