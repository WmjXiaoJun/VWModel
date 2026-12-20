"""Counterfactual evaluation (design doc 8.3 / 9.1).

For every matched pair we roll both branches out from the same initial state and
compare the *difference* of the predicted outcomes against the difference the
simulator produced.  A model that only memorises trajectories collapses here:
its two branches look identical, so both rho and the ordering accuracy drop.
"""
from __future__ import annotations

import numpy as np

from vwmodel.data.dataset import ShardDataset

SIGN = {"mass_up": -1, "mass_down": +1, "friction_up": -1, "friction_down": +1,
        "gravity_zero": -1, "gravity_up": +1}


def _rank(a: np.ndarray) -> np.ndarray:
    order = a.argsort()
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(a), dtype=np.float64)
    return ranks


def spearman(a, b) -> float:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.size < 2:
        return float("nan")
    ra, rb = _rank(a) - _rank(a).mean(), _rank(b) - _rank(b).mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 0 else float("nan")


def pair_groups(ds: ShardDataset):
    groups: dict[str, list[int]] = {}
    for i, ep in enumerate(ds._episodes):
        pid = ep.get("pair_id") or ""
        if pid:
            groups.setdefault(pid, []).append(i)
    out = []
    for pid, ids in groups.items():
        ref = [k for k in ids if ds._episodes[k].get("variant") == "ref"]
        cf = [k for k in ids if ds._episodes[k].get("variant") != "ref"]
        if ref and cf:
            out.append((pid, ref[0], cf))
    return out


def eval_counterfactual(ckpt: str, root_pairs: str, horizon: int = 30, n_pairs: int = 200,
                        device: str = "cuda", seed: int = 0) -> dict:
    import torch

    from vwmodel.eval.report import load_model

    model = load_model(ckpt, device)
    ds = ShardDataset(root_pairs, window=horizon, split="full")
    groups = pair_groups(ds)
    rng = np.random.default_rng(seed)
    pick = groups if len(groups) <= n_pairs else [groups[i] for i in
                                                  rng.choice(len(groups), n_pairs, replace=False)]
    rows = []
    with torch.no_grad():
        for pid, ref_i, cf_list in pick:
            # Same physical time window for every branch (the old code drew a
            # fresh random start for each sample, breaking the counterfactual).
            s_ref = ds.sample(ref_i, horizon, start=0)
            b_ref = {k: torch.from_numpy(v[None]).to(device) for k, v in s_ref.items()}
            p_ref = model.rollout(b_ref, horizon, teacher_prob=0.0)
            gt_ref = b_ref["pos"][:, 1:horizon + 1]
            pred_disp_ref = (p_ref["pos"][:, -1] - b_ref["pos"][:, 0]).norm(dim=-1)
            gt_disp_ref = (gt_ref[:, -1] - b_ref["pos"][:, 0]).norm(dim=-1)
            for cf_i in cf_list:
                variant = ds._episodes[cf_i].get("variant", "")
                s_cf = ds.sample(cf_i, horizon, start=0)
                b_cf = {k: torch.from_numpy(v[None]).to(device) for k, v in s_cf.items()}
                p_cf = model.rollout(b_cf, horizon, teacher_prob=0.0)
                gt_cf = b_cf["pos"][:, 1:horizon + 1]
                pred_disp_cf = (p_cf["pos"][:, -1] - b_cf["pos"][:, 0]).norm(dim=-1)
                gt_disp_cf = (gt_cf[:, -1] - b_cf["pos"][:, 0]).norm(dim=-1)
                mask = b_ref["entity_mask"]
                vals = {
                    "gt": float(((gt_disp_ref - gt_disp_cf)[0] * mask[0]).sum() / mask[0].sum()),
                    "pred": float(((pred_disp_ref - pred_disp_cf)[0] * mask[0]).sum() / mask[0].sum()),
                    "sign": SIGN.get(variant, 0),
                }
                rows.append(vals)
    gt = np.array([r["gt"] for r in rows])
    pr = np.array([r["pred"] for r in rows])
    sign = np.array([r["sign"] for r in rows])
    agree = np.mean(np.sign(pr - 0) == np.sign(gt - 0)) if len(rows) else float("nan")
    mono = np.mean(np.sign(sign) * np.sign(-gt) == np.sign(-pr) * np.sign(sign)) if len(rows) else float("nan")
    return {
        "n_pairs": len(rows),
        "spearman": spearman(gt, pr),
        "direction_accuracy": float(agree),
        "monotone_accuracy": float(mono),
        "cf_consistency_err": float(np.mean(np.abs(pr - gt))),
        "gt_mean_abs_diff": float(np.mean(np.abs(gt))),
    }
