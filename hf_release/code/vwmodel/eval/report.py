"""Build a metrics report for a checkpoint (design doc 9)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from vwmodel.data.dataset import ShardDataset
from vwmodel.eval.rollout import rollout_metrics, single_step_metrics


def load_model(ckpt: str, device: str = "cpu"):
    import torch

    from vwmodel import schema
    from vwmodel.models.world_model import WorldModel

    ck = torch.load(ckpt, map_location=device, weights_only=False)
    cfg = ck.get("cfg", {})
    # The production corpus/checkpoints are schema 1.1 (15 static dims), while
    # the module default is 1.0 so old tests/shards keep working.  Infer the
    # width from the first layer so CLI tools never construct a 14-dim model
    # and fail with a size mismatch on a 15-dim checkpoint.
    w = ck["model"].get("entity_in.0.weight")
    if w is not None:
        static_dim = int(w.shape[1]) - 6 - 3 - 3 - 3 - 6
        schema.activate("1.1" if static_dim >= 15 else "1.0")
    model = WorldModel(d=cfg.get("d", 128), layers=cfg.get("layers", 4),
                       heads=cfg.get("heads", 8), inducing=cfg.get("inducing", 32),
                       gravity_prior=bool(cfg.get("gravity_prior", False)),
                       action_scale=float(cfg.get("action_scale", 1.0)),
                       action_prior=bool(cfg.get("action_prior", False)),
                       contact_force_gate=bool(cfg.get("contact_force_gate", False)),
                       contact_friction=bool(cfg.get("contact_friction", False)),
                       use_geom=bool(cfg.get("use_geom", False)),
                       geom_static_only=bool(cfg.get("geom_static_only", False)),
                       input_norm=bool(cfg.get("input_norm", False)))
    # checkpoints trained before a buffer was introduced simply keep its default
    # (contact_bias = 0 means "uncalibrated", which is what they were)
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected keys in {ckpt}: {sorted(unexpected)}")
    model = model.to(device).eval()
    # checkpoint-side metadata: physical frames advanced per model call
    model.stride = int(cfg.get("stride", 1))
    return model


def build_report(ckpt: str, root: str = "data/shards", device: str = "cpu",
                 horizons=(1, 6, 24, 60), batch_size: int = 16, n_batches: int = 4,
                 out: str = "") -> dict:
    model = load_model(ckpt, device)
    ds = ShardDataset(root, window=max(horizons), split="val")
    res = {"ckpt": str(ckpt), "n_val": len(ds), "params": int(model.n_params())}
    res["single_step"] = single_step_metrics(model, ds, batch_size, n_batches, device)
    res["rollout"] = {}
    for h in horizons:
        r = rollout_metrics(model, ds, horizon=h, batch_size=batch_size,
                            n_batches=n_batches, device=device)
        res["rollout"][f"h{h}"] = {
            "mpjpe_m": float(r["mpjpe_m"][-1]),
            "rot_deg": float(r["rot_deg"][-1]),
            "vel_err": float(r["vel_err"][-1]),
            "stable_horizon": int(r["stable_horizon"]),
        }
    gate = {
        "1step_mpjpe_mm": res["single_step"]["mpjpe_mm"],
        "h6_mpjpe_cm": res["rollout"].get("h6", {}).get("mpjpe_m", math.nan) * 100,
        "h60_mpjpe_cm": res["rollout"].get("h60", {}).get("mpjpe_m", math.nan) * 100,
        "stable_horizon": res["rollout"].get("h60", {}).get("stable_horizon", 0),
    }
    gate["pass"] = {
        "single_step_lt_5mm": gate["1step_mpjpe_mm"] < 5.0,
        "h6_lt_2cm": gate["h6_mpjpe_cm"] < 2.0,
        "h60_lt_10cm": gate["h60_mpjpe_cm"] < 10.0,
        "stable_gt_90": gate["stable_horizon"] > 90,
    }
    res["gate"] = gate
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default="data/shards")
    ap.add_argument("--out", default="runs/report.json")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--n-batches", type=int, default=4)
    a = ap.parse_args(argv)
    res = build_report(a.ckpt, a.root, a.device, batch_size=a.batch_size,
                       n_batches=a.n_batches, out=a.out)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
