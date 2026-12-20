"""Train zero-init LoRA adapters on a frozen best model for a new domain.

    python tools/train_lora.py --base runs/loop/best_v12/ckpt_final.pt \
        --root data/shards_class_v1 --out runs/class_lora_s1 --steps 300

Base weights are frozen.  Saves adapter-only ckpt_lora_final.pt and a merged
normal checkpoint ckpt_merged.pt that all existing eval tools can load.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from vwmodel.data.dataset import collate
from vwmodel.eval.report import load_model
from vwmodel.models.lora import (add_lora, load_lora_state, lora_state_dict,
                                 merge_lora_)
from vwmodel.train.engine import build_dataset, contact_targets
from vwmodel.train.losses import (contact_loss, dynamics_loss,
                                  entity_weight_from_action)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="runs/loop/best_v12/ckpt_final.pt")
    ap.add_argument("--root", default="data/shards_class_v1")
    ap.add_argument("--out", default="runs/class_lora_s1")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--h-start", type=int, default=8)
    ap.add_argument("--h-end", type=int, default=30)
    ap.add_argument("--p-start", type=float, default=0.85)
    ap.add_argument("--p-end", type=float, default=0.15)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--gamma", type=float, default=0.98)
    ap.add_argument("--contact-weight", type=float, default=0.35)
    ap.add_argument("--acted-weight", type=float, default=20.0)
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--classes", default="",
                    help="comma-separated class_name filter for class pilot roots")
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed + 1)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tr = build_dataset(a.root, max(a.h_end, 16), "train", a.stride)
    if a.classes:
        keep = {x.strip() for x in a.classes.split(",") if x.strip()}
        tr._ids = [i for i in tr._ids
                   if tr._episodes[i].get("class_name") in keep]
        print("class filter", sorted(keep), "train episodes", len(tr._ids), flush=True)
    model = load_model(a.base, a.device)
    for p in model.parameters():
        p.requires_grad_(False)
    n_wrapped, trainable, total = add_lora(model, rank=a.rank, alpha=a.alpha)
    print("lora wrapped=%d trainable=%d total=%d" % (n_wrapped, trainable, total), flush=True)
    base_ck = torch.load(a.base, map_location="cpu", weights_only=False)
    cfg = dict(base_ck.get("cfg", {}))
    cfg.update({"lora_rank": a.rank, "lora_alpha": a.alpha, "lora_base": a.base,
                "lora_steps": a.steps, "lora_lr": a.lr})
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=a.lr, weight_decay=0.0)
    sigma = torch.tensor(tr.sigma, dtype=torch.float32)
    pos_scale = (getattr(tr, "sigma_pos_inc", None) or 0.0085) * getattr(tr, "stride", 1)
    history = {"steps": [], "loss": [], "terms": []}
    t0 = time.time()

    def save(tag):
        torch.save({"lora": lora_state_dict(model), "base": a.base, "cfg": cfg},
                   out / ("ckpt_lora_%s.pt" % tag))
        # merged copy for standard evaluation; rebuild wrapper? We merge only at final.
        # For intermediate saves, merge is expensive/destructive; so only final below.

    for step in range(1, a.steps + 1):
        frac = (step - 1) / max(a.steps - 1, 1)
        horizon = int(round(a.h_start + (a.h_end - a.h_start) * frac))
        p_gt = float(a.p_start + (a.p_end - a.p_start) * frac)
        model.train()
        idx = rng.integers(0, len(tr), size=a.batch_size)
        batch = collate([tr.sample(int(i), horizon) for i in idx])
        batch = {k: v.to(a.device) for k, v in batch.items()}
        pred = model.rollout(batch, horizon, teacher_prob=p_gt, noise_std=1.0)
        target = {k: batch[k][:, 1:horizon + 1] for k in ("pos", "quat", "linvel", "angvel")}
        loss, terms = dynamics_loss(
            pred, target, batch["entity_mask"], sigma, gamma=a.gamma,
            pos_scale=pos_scale,
            entity_weight=entity_weight_from_action(batch.get("action"), acted=a.acted_weight),
            loss_mode="clamp", horizon_mode="gamma", horizon_scale="none",
            huber_delta=1.0, horizon_alpha=0.75)
        cl, cv = contact_loss(pred, contact_targets(batch, a.device), batch["entity_mask"])
        loss = loss + a.contact_weight * cl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        history["steps"].append(step); history["loss"].append(float(loss.detach())); history["terms"].append({k: float(v) for k, v in terms.items()})
        if step % a.log_every == 0 or step == 1:
            print("[%4d] h=%2d p=%.2f loss=%.4f %s (%.0fs)" % (
                step, horizon, p_gt, float(loss),
                {k: round(float(v), 3) for k, v in terms.items()}, time.time() - t0), flush=True)
        if step % a.save_every == 0 or step == a.steps:
            save("step%d" % step if step < a.steps else "final")
            (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")

    # merge the final adapter into base weights -> normal state_dict names
    merge_lora_(model)
    torch.save({"model": model.state_dict(), "cfg": cfg}, out / "ckpt_merged.pt")
    print("saved merged", out / "ckpt_merged.pt", flush=True)


if __name__ == "__main__":
    main()
