"""Stage 2: multi-step rollout training with a horizon curriculum."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from vwmodel import schema
from vwmodel.data.dataset import collate
from vwmodel.train.engine import build_dataset, evaluate


def train_rollout(root: str, out_dir: str, steps: int = 1500, batch_size: int = 16,
                  h_start: int = 2, h_end: int = 12, p_start: float = 1.0,
                  p_end: float = 0.0, lr: float = 1.5e-4, weight_decay: float = 1e-4,
                  d: int = 128, layers: int = 4, heads: int = 8, inducing: int = 32,
                  gamma: float = 0.85, device: str | None = None, seed: int = 0,
                  init: str = "", log_every: int = 20, save_every: int = 500,
                  contact_weight: float = 0.35, bias_weight: float = 0.0,
                  use_ema: bool = True, gravity_prior: bool = False, stride: int = 1,
                  action_scale: float = 1.0, action_prior: bool = False,
                  contact_force_gate: bool = False, contact_friction: bool = False,
                  rest_start_p: float = 0.0, acc_weight: float = 0.0,
                  acted_weight: float = 20.0, loss_mode: str = "clamp",
                  horizon_mode: str = "gamma", horizon_scale: str = "none",
                  huber_delta: float = 1.0, horizon_alpha: float = 0.75,
                  use_geom: bool = False, geom_lr: float = 3e-4,
                  freeze_backbone: bool = False, geom_static_only: bool = False,
                  dynamic_only_loss: bool = False, input_norm: bool = False):
    import torch

    from vwmodel.models.world_model import WorldModel
    from vwmodel.train.ema import EMA
    from vwmodel.train.engine import contact_targets
    from vwmodel.train.losses import (acted_dv_loss, bias_loss, contact_loss,
                                      dynamics_loss, entity_weight_from_action)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 1)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tr = build_dataset(root, max(h_end, 16), "train", stride, rest_start_p)
    va = build_dataset(root, max(h_end, 16), "val", stride)
    model = WorldModel(d=d, layers=layers, heads=heads, inducing=inducing,
                       contact_head=True, gravity_prior=gravity_prior,
                       action_scale=action_scale, action_prior=action_prior,
                       contact_force_gate=contact_force_gate,
                       contact_friction=contact_friction,
                       use_geom=use_geom, geom_static_only=geom_static_only,
                       input_norm=input_norm).to(device)
    if init:
        ck = torch.load(init, map_location=device)
        # new structural parameters (e.g. contact_damp) may be absent from an
        # older checkpoint; they keep their initialisation, everything else must match
        _, unexpected = model.load_state_dict(ck["model"], strict=False)
        if unexpected:
            raise RuntimeError(f"unexpected keys loading {init}: {sorted(unexpected)}")
        init_norm = bool(ck.get("cfg", {}).get("input_norm", False))
        print(f"initialised from {init}", flush=True)
    else:
        init_norm = False
    if input_norm and not init_norm:
        # Fold the input scaling into the first linear layer so a checkpoint
        # trained on raw scales has *identical* outputs at initialization.
        # forward multiplies features by input_scale; W_new = W_old / scale.
        with torch.no_grad():
            model.entity_in[0].weight.div_(model.input_scale.unsqueeze(0))
        print("folded input whitening into entity_in[0]", flush=True)
    if freeze_backbone:
        if not use_geom:
            raise ValueError("--freeze-backbone only makes sense with --geom")
        for name, p in model.named_parameters():
            if not name.startswith("geom_"):
                p.requires_grad_(False)
    if use_geom:
        # The geometry adapter starts behind a zero gate: its gradient is
        # structurally small at first, so it needs a larger step than the
        # already-converged backbone (which should move at a low LR only).
        geom_params = [p for n, p in model.named_parameters() if n.startswith("geom_")]
        base_params = [p for n, p in model.named_parameters() if not n.startswith("geom_")]
        opt = torch.optim.AdamW([
            {"params": base_params, "lr": lr},
            {"params": geom_params, "lr": geom_lr},
        ], weight_decay=weight_decay)
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    ema = EMA(model) if use_ema else None
    sigma = torch.tensor(tr.sigma, dtype=torch.float32)
    pos_scale = (getattr(tr, "sigma_pos_inc", None) or 0.0085) * getattr(tr, "stride", 1)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    history = {"steps": [], "train": [], "val": []}
    t0 = time.time()
    for step in range(1, steps + 1):
        frac = (step - 1) / max(steps - 1, 1)
        horizon = int(round(h_start + (h_end - h_start) * frac))
        p_gt = float(p_start + (p_end - p_start) * frac)
        model.train()
        idx = rng.integers(0, len(tr), size=batch_size)
        batch = collate([tr.sample(int(i), horizon) for i in idx])
        batch = {k: v.to(device) for k, v in batch.items()}
        pred = model.rollout(batch, horizon, teacher_prob=p_gt, noise_std=1.0)
        target = {k: batch[k][:, 1:horizon + 1] for k in ("pos", "quat", "linvel", "angvel")}
        loss_mask = batch["entity_mask"]
        if dynamic_only_loss:
            loss_mask = loss_mask & (batch["static"][..., schema.S_TYPE.start] > 0.5)
        loss, terms = dynamics_loss(pred, target, loss_mask, sigma, gamma=gamma,
                                    pos_scale=pos_scale,
                                    entity_weight=entity_weight_from_action(
                                        batch.get("action"), acted=acted_weight),
                                    loss_mode=loss_mode, horizon_mode=horizon_mode,
                                    horizon_scale=horizon_scale,
                                    huber_delta=huber_delta,
                                    horizon_alpha=horizon_alpha)
        cl, cv = contact_loss(pred, contact_targets(batch, device), batch["entity_mask"])
        loss = loss + contact_weight * cl
        terms["contact"] = cv
        if acc_weight > 0:
            al, av = acted_dv_loss(pred, target, batch)
            loss = loss + acc_weight * al
            terms["acc"] = av
        if bias_weight > 0:
            bl = bias_loss(pred, target, batch["entity_mask"], sigma)
            loss = loss + bias_weight * bl
            terms["bias"] = float(bl)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if ema is not None:
            ema.update(model)
        if step % log_every == 0:
            vloss = evaluate(model, va, sigma, device, batch_size, gamma,
                             pos_scale=pos_scale, loss_mode=loss_mode,
                             horizon_mode=horizon_mode, horizon_scale=horizon_scale,
                             huber_delta=huber_delta, acted_weight=acted_weight,
                             horizon_alpha=horizon_alpha,
                             dynamic_only_loss=dynamic_only_loss)
            history["steps"].append(step)
            history["train"].append({"h": horizon, "p": round(p_gt, 3),
                                     **{k: round(float(v), 5) for k, v in terms.items()}})
            history["val"].append({k: round(float(v), 5) for k, v in vloss.items()})
            print("[%4d] h=%2d p=%.2f loss=%.4f %s | val=%s (%.0fs)" % (
                step, horizon, p_gt, float(loss.detach()),
                {k: round(float(v), 3) for k, v in terms.items()},
                {k: round(float(v), 4) for k, v in vloss.items()}, time.time() - t0), flush=True)
            # keep the curve on disk even if the process is interrupted
            (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        if save_every and step % save_every == 0:
            sd = ema.state_dict() if ema is not None else model.state_dict()
            torch.save({"model": sd, "cfg": dict(
                d=d, layers=layers, heads=heads, inducing=inducing,
                window=max(h_end, 16), gravity_prior=gravity_prior,
                action_prior=action_prior, action_scale=action_scale,
                contact_force_gate=contact_force_gate,
                contact_friction=contact_friction, use_geom=use_geom,
                geom_static_only=geom_static_only, stride=stride,
                loss_mode=loss_mode, horizon_mode=horizon_mode,
                horizon_scale=horizon_scale, horizon_alpha=horizon_alpha,
                huber_delta=huber_delta, acted_weight=acted_weight,
                h_start=h_start, h_end=h_end, steps=steps, lr=lr, gamma=gamma,
                p_start=p_start, p_end=p_end, contact_weight=contact_weight,
                dynamic_only_loss=dynamic_only_loss, input_norm=input_norm)},
                out / "ckpt_last.pt")
    sd = ema.state_dict() if ema is not None else model.state_dict()
    torch.save({"model": sd, "cfg": dict(
        d=d, layers=layers, heads=heads, inducing=inducing, window=max(h_end, 16),
        gravity_prior=gravity_prior, action_prior=action_prior,
        action_scale=action_scale, contact_friction=contact_friction,
        contact_force_gate=contact_force_gate, use_geom=use_geom,
        geom_static_only=geom_static_only, stride=stride,
        loss_mode=loss_mode, horizon_mode=horizon_mode,
        horizon_scale=horizon_scale, horizon_alpha=horizon_alpha,
        huber_delta=huber_delta, acted_weight=acted_weight,
        h_start=h_start, h_end=h_end, steps=steps, lr=lr, gamma=gamma,
        p_start=p_start, p_end=p_end, contact_weight=contact_weight,
        dynamic_only_loss=dynamic_only_loss, input_norm=input_norm)},
        out / "ckpt_final.pt")
    (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    return {"model": model, "history": history}


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/shards")
    ap.add_argument("--out", default="runs/stage2")
    ap.add_argument("--init", default="runs/stage1/ckpt_final.pt")
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--h-start", type=int, default=2)
    ap.add_argument("--h-end", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--gamma", type=float, default=0.9)
    ap.add_argument("--p-start", type=float, default=0.9)
    ap.add_argument("--p-end", type=float, default=0.0)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--bias-weight", type=float, default=0.0)
    ap.add_argument("--no-ema", action="store_true")
    ap.add_argument("--gravity-prior", action="store_true")
    ap.add_argument("--action-prior", action="store_true")
    ap.add_argument("--contact-force-gate", action="store_true")
    ap.add_argument("--contact-friction", action="store_true")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--contact-weight", type=float, default=0.35)
    ap.add_argument("--rest-start-p", type=float, default=0.0)
    ap.add_argument("--acc-weight", type=float, default=0.0)
    ap.add_argument("--acted-weight", type=float, default=20.0)
    ap.add_argument("--loss-mode", choices=("clamp", "huber"), default="clamp")
    ap.add_argument("--horizon-mode", choices=("gamma", "uniform"), default="gamma")
    ap.add_argument("--horizon-scale", choices=("none", "sqrt", "linear", "power"), default="none")
    ap.add_argument("--horizon-alpha", type=float, default=0.75)
    ap.add_argument("--huber-delta", type=float, default=1.0)
    ap.add_argument("--geom", action="store_true",
                    help="add explicit support/contact pair geometry features")
    ap.add_argument("--geom-lr", type=float, default=3e-4)
    ap.add_argument("--freeze-backbone", action="store_true",
                    help="train only the geometry adapter (ablation)")
    ap.add_argument("--geom-static-only", action="store_true",
                    help="use only the 14 static-support features (zero dyn-neighbour block)")
    ap.add_argument("--dynamic-loss", action="store_true",
                    help="exclude static bodies from the dynamics loss denominator")
    ap.add_argument("--input-norm", action="store_true",
                    help="whiten pos/lin/ang/action + half-extent inputs (foldable warm start)")
    a = ap.parse_args(argv)
    train_rollout(root=a.root, out_dir=a.out, steps=a.steps, batch_size=a.batch_size,
                  h_start=a.h_start, h_end=a.h_end, lr=a.lr, device=a.device,
                  init=a.init, log_every=a.log_every, gamma=a.gamma,
                  p_start=a.p_start, p_end=a.p_end, save_every=a.save_every,
                  bias_weight=a.bias_weight, use_ema=not a.no_ema,
                  gravity_prior=a.gravity_prior, d=a.d, layers=a.layers, stride=a.stride,
                  action_prior=a.action_prior, rest_start_p=a.rest_start_p,
                  acc_weight=a.acc_weight, contact_force_gate=a.contact_force_gate,
                  contact_friction=a.contact_friction,
                  contact_weight=a.contact_weight, acted_weight=a.acted_weight,
                  loss_mode=a.loss_mode, horizon_mode=a.horizon_mode,
                  horizon_scale=a.horizon_scale, huber_delta=a.huber_delta,
                  horizon_alpha=a.horizon_alpha, use_geom=a.geom, geom_lr=a.geom_lr,
                  freeze_backbone=a.freeze_backbone,
                  geom_static_only=a.geom_static_only,
                  dynamic_only_loss=a.dynamic_loss, input_norm=a.input_norm)


if __name__ == "__main__":
    main()
