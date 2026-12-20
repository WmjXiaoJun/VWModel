"""Evaluate a deterministic ensemble of stride-2 checkpoints on the frozen 72.

Ensemble rule: every model sees the *same* current state; average their
predicted dv/dw (and contact logits), integrate once with the integrator.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bench_fast as bf
from vwmodel import schema
from vwmodel.eval.report import load_model
from vwmodel.models import integrator as ig
from vwmodel.eval.metrics import mpjpe_m


def rollout_ensemble(models, batch, horizon):
    pos, quat = batch["pos"][:, 0], batch["quat"][:, 0]
    lin, ang = batch["linvel"][:, 0], batch["angvel"][:, 0]
    outs = []
    static_mask = (batch["static"][..., schema.S_TYPE][..., 1] > 0.5).unsqueeze(-1)
    for k in range(horizon):
        oo = [m(static=batch["static"], pos=pos, quat=quat, lin=lin, ang=ang,
                action=batch["action"][:, k], glob=batch["glob"][:, k],
                entity_mask=batch["entity_mask"]) for m in models]
        dv = torch.stack([o["dv"] for o in oo]).mean(0)
        dw = torch.stack([o["dw"] for o in oo]).mean(0)
        cl = torch.stack([o["contact_logit"] for o in oo]).mean(0)
        dt = (batch["glob"][:, k, schema.G_DT] / 60.0).to(pos.dtype)
        p, q, v, w = ig.integrate(pos, quat, lin, ang, dv, dw, dt=dt)
        p = torch.where(static_mask, pos, p); q = torch.where(static_mask, quat, q)
        v = torch.where(static_mask, torch.zeros_like(v), v)
        w = torch.where(static_mask, torch.zeros_like(w), w)
        outs.append({"pos": p, "contact_logit": cl})
        pos, quat, lin, ang = p, q, v, w
    return {k: torch.stack([o[k] for o in outs], 1) for k in outs[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    data, fams, keys = bf.load_frozen(str(ROOT / "data/shards_v11"))
    models = [load_model(c, a.device).eval() for c in a.ckpts]
    for m in models:
        for p in m.parameters():
            p.requires_grad_(False)
    tlen = int(np.asarray(data["time_mask"]).sum(-1)[0])
    starts = bf.window_starts(tlen, a.horizon, 3)
    steps = a.horizon // 2
    recs = []
    for st in starts:
        for start in range(0, len(keys), 24):
            idx = list(range(start, min(start + 24, len(keys))))
            b = {k: v.to(a.device) for k, v in bf.make_batch(data, idx, st, a.horizon, 2).items()}
            with torch.no_grad():
                pp = rollout_ensemble(models, b, steps)["pos"].cpu().numpy()
            gt = b["pos"][:, 1:].cpu().numpy()
            mask = b["entity_mask"].cpu().numpy()
            for j in range(len(idx)):
                vals = [bf.mpjpe_m(pp[j:j + 1, t:t + 1], gt[j:j + 1, t:t + 1],
                                   mask[j:j + 1]) for t in range(steps)]
                recs.append(float(np.mean(vals)))
    res = {"ckpts": a.ckpts, "horizon": a.horizon,
           "h60_cm": round(float(np.mean(recs)) * 100, 3)}
    print(json.dumps(res, ensure_ascii=False))
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
