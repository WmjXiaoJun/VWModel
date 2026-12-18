"""Full acceptance report against design doc 9.2."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from vwmodel.data.dataset import ShardDataset
from vwmodel.eval.counterfactual import eval_counterfactual
from vwmodel.eval.report import load_model
from vwmodel.eval.rollout import rollout_metrics, single_step_metrics

GATES = {
    "single_step_mpjpe_mm": ("<", 5.0),
    "h6_mpjpe_cm": ("<", 2.0),
    "h60_mpjpe_cm": ("<", 10.0),
    "stable_horizon": (">", 90),
    "contact_f1": (">", 0.85),
    "counterfactual_rho": (">", 0.8),
    "n32_error_increase": ("<", 0.30),
}


def per_family_rollout(model, ds, horizon: int = 60, device: str = "cuda",
                       max_per_family: int = 8) -> dict:
    """Free-rollout error grouped by scene family (diagnostic, not a gate)."""
    import numpy as np
    import torch

    from vwmodel.data.dataset import collate
    from vwmodel.eval.metrics import mpjpe_m

    groups: dict[str, list[int]] = {}
    for i in range(len(ds)):
        fam = ds._episodes[ds._ids[i]].get("family", "?")
        groups.setdefault(fam, []).append(i)
    out = {}
    for fam, ids in sorted(groups.items()):
        if len(ids) < 2:
            continue
        pick = ids[:max_per_family]
        batch = {k: v.to(device) for k, v in collate([ds.sample(i, horizon) for i in pick]).items()}
        with torch.no_grad():
            pred = model.rollout(batch, horizon, teacher_prob=0.0)
        mask = batch["entity_mask"].cpu().numpy()
        gt = batch["pos"][:, 1:horizon + 1].cpu().numpy()
        pp = pred["pos"].cpu().numpy()
        row = {}
        for h in (6, 24, 60):
            if h <= horizon:
                row[f"h{h}_cm"] = round(mpjpe_m(pp[:, :h], gt[:, :h], mask) * 100, 2)
        out[fam] = {"n": len(ids), **row}
    return out


def _pass(value: float, op: str, thr: float) -> bool:
    if value is None or value != value:
        return False
    return value < thr if op == "<" else value > thr


def evaluate_all(ckpt: str, root: str = "data/shards_big",
                 root_stress: str = "data/shards_stress",
                 root_pairs: str = "data/shards_pairs",
                 root_pile: str = "data/shards_pile_eval",
                 device: str = "cuda", batch_size: int = 16, n_batches: int = 4,
                 out: str = "runs/gate.json", stride: int = 1) -> dict:
    model = load_model(ckpt, device)
    stride = int(stride)
    ds = ShardDataset(root, window=max(1, 120 // stride), split="val", stride=stride)
    res: dict = {"ckpt": ckpt, "params": int(model.n_params()), "n_val": len(ds),
                  "stride": stride}

    res["single_step"] = single_step_metrics(model, ds, batch_size, n_batches, device)

    roll = {}
    for h in (6, 24, 60, 120):
        steps = max(1, -(-h // stride))        # ceil: never evaluate a shorter horizon
        r = rollout_metrics(model, ds, horizon=steps, batch_size=batch_size,
                            n_batches=max(2, n_batches // 2), device=device)
        roll[f"h{h}"] = {
            "mpjpe_m": float(r["mpjpe_m"][-1]),
            "rot_deg": float(r["rot_deg"][-1]),
            "vel_err": float(r["vel_err"][-1]),
            "eval_frames": steps * stride,
            "stable_horizon": int(r["stable_horizon"]) * stride,   # physics frames
            "contact_f1": float(r.get("contact_f1", float("nan"))),
        }
    res["rollout"] = roll

    # length generalisation: same family (dense pile), 12-20 vs 20-28 entities
    try:
        ds_base = ShardDataset(root_pile, window=16, split="full")
        ds_stress = ShardDataset(root_stress, window=16, split="full")
        base_m = single_step_metrics(model, ds_base, batch_size, n_batches, device)
        st = single_step_metrics(model, ds_stress, batch_size, n_batches, device)
        res["stress"] = {"base_n": len(ds_base), "stress_n": len(ds_stress),
                         "base_mpjpe_mm": base_m["mpjpe_mm"], "mpjpe_mm": st["mpjpe_mm"],
                         "error_increase": float(st["mpjpe_mm"] / max(base_m["mpjpe_mm"], 1e-9) - 1.0)}
    except Exception as exc:
        res["stress"] = {"error": repr(exc)}

    try:
        res["counterfactual"] = eval_counterfactual(ckpt, root_pairs, horizon=30,
                                                    n_pairs=120, device=device)
    except Exception as exc:
        res["counterfactual"] = {"error": repr(exc)}

    # per-family breakdown: the global average hides which dynamics are unsolved
    try:
        res["per_family"] = per_family_rollout(model, ds, horizon=max(1, -(-60 // stride)),
                                               device=device, max_per_family=8)
    except Exception as exc:
        res["per_family"] = {"error": repr(exc)}

    # the val split is not guaranteed to follow the documented family mix (extra
    # episodes were generated for hard families), so re-weight it explicitly
    try:
        from vwmodel.factory.scenes import DEFAULT_WEIGHTS

        fam = res["per_family"]
        w = {f: DEFAULT_WEIGHTS.get(f, 0.0) for f in fam if isinstance(fam[f], dict)}
        tot = sum(w.values()) or 1.0
        res["balanced"] = {
            "weights": {k: round(v / tot, 3) for k, v in w.items()},
            "h6_cm": round(sum(w[f] * fam[f]["h6_cm"] for f in w) / tot, 2),
            "h24_cm": round(sum(w[f] * fam[f]["h24_cm"] for f in w) / tot, 2),
            "h60_cm": round(sum(w[f] * fam[f]["h60_cm"] for f in w) / tot, 2),
        }
    except Exception as exc:
        res["balanced"] = {"error": repr(exc)}

    values = {
        "single_step_mpjpe_mm": res["single_step"]["mpjpe_mm"],
        "h6_mpjpe_cm": roll["h6"]["mpjpe_m"] * 100.0,
        "h60_mpjpe_cm": roll["h60"]["mpjpe_m"] * 100.0,
        "stable_horizon": roll["h120"]["stable_horizon"],   # already in frames
        "contact_f1": roll["h6"]["contact_f1"],
        "counterfactual_rho": res["counterfactual"].get("spearman", float("nan")),
        "n32_error_increase": res["stress"].get("error_increase", float("nan")),
    }
    res["gates"] = {k: {"value": float(v) if v == v else None,
                        "op": GATES[k][0], "threshold": GATES[k][1],
                        "pass": bool(_pass(v, *GATES[k]))} for k, v in values.items()}
    res["all_pass"] = all(g["pass"] for g in res["gates"].values())
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default="data/shards_big")
    ap.add_argument("--root-stress", default="data/shards_stress")
    ap.add_argument("--root-pairs", default="data/shards_pairs")
    ap.add_argument("--root-pile", default="data/shards_pile_eval")
    ap.add_argument("--out", default="runs/gate.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-batches", type=int, default=4)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args(argv)
    res = evaluate_all(a.ckpt, root=a.root, root_stress=a.root_stress, root_pairs=a.root_pairs,
                       root_pile=a.root_pile, device=a.device, batch_size=a.batch_size,
                       n_batches=a.n_batches, out=a.out, stride=a.stride)
    for fam, row in (res.get("per_family") or {}).items():
        print("  %-16s %s" % (fam, row))
    if isinstance(res.get("balanced"), dict) and "h60_cm" in res["balanced"]:
        print("  %-16s %s" % ("balanced(doc mix)", res["balanced"]))
    for k, v in res["gates"].items():
        print("  %-24s %-10s %-8s %s" % (k, ("%.3f" % v["value"]) if v["value"] is not None else "NA",
                                         v["op"] + str(v["threshold"]), "PASS" if v["pass"] else "FAIL"))
    print("all_pass:", res["all_pass"])


if __name__ == "__main__":
    main()
