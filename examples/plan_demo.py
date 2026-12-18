"""Branch fantasy demo: one scene, several candidate pushes, ranked by the model.

This is the capability the model is actually good at today: it does not need to
know the exact landing point, it needs to rank candidate actions correctly.
Ground truth comes from MuJoCo so the ranking can be checked.
"""
from __future__ import annotations

import numpy as np

from vwmodel.api import WorldModel
from vwmodel.factory.backends.mujoco_backend import MujocoBackend
from vwmodel.plan.eval_planning import _batch_from_traj, _scaled_spec

SCENE = ("collision", 100418)
FORCES = (0.2, 0.5, 1.0, 2.0, 3.0)
TARGET_X = 2.5


def main() -> None:
    world = WorldModel.load("runs/stage2_f/ckpt_final.pt")
    be = MujocoBackend()
    rows = []
    for k in FORCES:
        tr = be.rollout([_scaled_spec(SCENE[0], SCENE[1], k)])[0]
        import torch

        batch = {kk: torch.from_numpy(v).cuda()
                 for kk, v in _batch_from_traj(tr, 4, 15).items()}
        pred = world._m.rollout(batch, 15, teacher_prob=0.0)
        px = float(pred["pos"][0, -1, 1, 0])
        tx = float(tr.pos[60, 1, 0])
        rows.append((k, tx, px))

    print("push   true_x   model_x   |model-target|   |true-target|")
    for k, tx, px in rows:
        print("%4.1fx  %6.2f   %7.2f   %12.2f   %12.2f"
              % (k, tx, px, abs(px - TARGET_X), abs(tx - TARGET_X)))

    best_model = min(rows, key=lambda r: abs(r[2] - TARGET_X))
    best_true = min(rows, key=lambda r: abs(r[1] - TARGET_X))
    print()
    print("model would choose  %.1fx  (true outcome %.2f m)" % (best_model[0], best_model[1]))
    print("oracle would choose %.1fx  (true outcome %.2f m)" % (best_true[0], best_true[1]))
    regret = abs(best_model[1] - TARGET_X) - abs(best_true[1] - TARGET_X)
    print("regret: %.2f m" % regret)


if __name__ == "__main__":
    main()
