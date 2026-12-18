"""Closed-loop planning check: world model proposes, simulator verifies.

For one scene we
  1. rebuild the SceneSpec from the dataset metadata,
  2. simulate K force multipliers in MuJoCo  -> ground-truth outcome per branch,
  3. roll the world model out for the same K branches from the identical initial state,
  4. let a Selector (cost or Laya) pick a branch from the *predicted* outcomes,
  5. compare the true outcome of the chosen branch against the best achievable one.

Regret > 0 means the model's ranking disagreed with the simulator's.
"""
from __future__ import annotations

import copy

import numpy as np

from vwmodel import schema as _schema

from vwmodel import schema
from vwmodel.data.dataset import ShardDataset
from vwmodel.factory import scenes
from vwmodel.factory.backends.mujoco_backend import MujocoBackend
from vwmodel.plan.selector import Branch, CostSelector


def _scaled_spec(family: str, seed: int, k: float):
    spec = scenes.make_scene(family, seed)
    spec = copy.deepcopy(spec)
    for a in spec.actions:
        a.magnitude = float(a.magnitude * k)
    return spec


def _rescale(glob: np.ndarray, stride: int) -> np.ndarray:
    if stride != 1:
        glob = glob.copy()
        glob[..., _schema.G_DT] = glob[..., _schema.G_DT] * stride
    return glob


def _batch_from_traj(traj, stride: int, steps: int):
    """Build a model batch from a trajectory's first (steps*stride+1) frames."""
    idx = np.arange(0, steps * stride + 1, stride)
    n = traj.static.shape[0]
    return {
        "static": traj.static[None].astype(np.float32),
        "pos": traj.pos[idx][None].astype(np.float32),
        "quat": traj.quat[idx][None].astype(np.float32),
        "linvel": traj.linvel[idx][None].astype(np.float32),
        "angvel": traj.angvel[idx][None].astype(np.float32),
        "action": traj.action[idx][None].astype(np.float32),
        # the model is trained on stride-k samples, where glob[G_DT] = k;
        # skipping this makes every evaluation see a 1-frame step and the model
        # under-predict velocity by the stride factor.
        "glob": _rescale(traj.glob[idx][None].astype(np.float32), stride),
        "entity_mask": np.ones((1, n), bool),
        "time_mask": np.ones((1, len(idx)), bool),
    }


def evaluate_planning(ckpt: str, root: str = "data/shards_big", n_episodes: int = 8,
                      scales=(0.4, 0.7, 1.0, 1.4, 1.8), stride: int = 4, steps: int = 15,
                      target_x: float = 2.5, device: str = "cuda", selector=None,
                      selector_name: str = "cost", seed: int = 0) -> dict:
    import torch

    from vwmodel.eval.report import load_model

    model = load_model(ckpt, device)
    model.eval()
    ds = ShardDataset(root, window=steps, split="val", stride=stride)
    rng = np.random.default_rng(seed)
    picks = rng.choice(len(ds), size=min(n_episodes, len(ds)), replace=False)
    sel = selector or CostSelector()
    backend = MujocoBackend()
    rows = []
    for ep in picks:
        meta = ds._episodes[ds._ids[int(ep)]]
        family, sd = meta.get("family"), meta.get("seed")
        if family not in scenes.BUILDERS or sd is None:
            continue
        try:
            trajs = backend.rollout([_scaled_spec(family, sd, k) for k in scales])
        except Exception:
            continue
        branches, truth = [], []
        for bi, (k, tr) in enumerate(zip(scales, trajs)):
            batch = {kk: torch.from_numpy(vv).to(device) for kk, vv in
                     _batch_from_traj(tr, stride, steps).items()}
            with torch.no_grad():
                pred = model.rollout(batch, steps)
            target = 1
            px = float(pred["pos"][0, -1, target, 0])
            tx = float(tr.pos[steps * stride, target, 0])
            speed = float(np.linalg.norm(tr.linvel[: steps * stride, target], axis=-1).max())
            branches.append(Branch(
                id=bi, cost=abs(px - target_x), feasible=True,
                description=("force x%.1f: crate ends near x=%.2f, peak speed %.2f m/s"
                             % (k, px, speed))))
            truth.append(abs(tx - target_x))
        best_pred = min(branches, key=lambda b: b.cost)
        chosen = sel.select(branches) if isinstance(sel, CostSelector) else sel.select(
            branches, goal="push the crate to x=%.1f" % target_x)
        rows.append({
            "family": family, "seed": int(sd),
            "pred_cost_at_choice": branches[chosen].cost,
            "true_cost_at_choice": truth[chosen],
            "best_true_cost": float(min(truth)),
            "regret": truth[chosen] - min(truth),
            "oracle_pick_matches": int(np.argmin(truth)) == chosen,
            "pred_pick_equals_cost": best_pred.id == chosen,
            "costs_true": [round(t, 3) for t in truth],
            "costs_pred": [round(b.cost, 3) for b in branches],
        })
    reg = [r["regret"] for r in rows]
    return {
        "selector": selector_name,
        "n": len(rows),
        "mean_regret_m": float(np.mean(reg)) if reg else float("nan"),
        "picked_oracle_rate": float(np.mean([r["oracle_pick_matches"] for r in rows])) if rows else float("nan"),
        "rows": rows,
    }
