"""Training engine: windows from shards -> teacher forced multi-step loss."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from vwmodel import schema
from vwmodel.data.dataset import ShardDataset, collate


def build_dataset(root: str, window: int, split: str, stride: int = 1,
                  rest_start_p: float = 0.0) -> ShardDataset:
    return ShardDataset(root, window=window, split=split, stride=stride,
                        rest_start_p=rest_start_p)


def next_batch(ds: ShardDataset, batch_size: int, rng: np.random.Generator):
    idx = rng.integers(0, len(ds), size=batch_size)
    return collate([ds[int(i)] for i in idx])


def contact_targets(batch, device="cpu"):
    """Geometric contact labels for the transitions t -> t+1."""
    import torch

    from vwmodel.factory.contact_label import contact_batch, contact_batch_shaped, shapes_from_static

    pos = batch["pos"].detach().cpu().numpy()
    quat = batch["quat"].detach().cpu().numpy()
    static = batch["static"].detach().cpu().numpy()
    half = static[:, :, schema.S_HALF] * schema.HALF_SCALE
    b, t = pos.shape[:2]
    flat_pos = pos[:, 1:].reshape(b * (t - 1), pos.shape[2], 3)
    flat_quat = quat[:, 1:].reshape(b * (t - 1), quat.shape[2], 4)
    flat_half = np.repeat(half, t - 1, axis=0)
    # shape-aware labels: a sphere is not its bounding cube, and a capsule lying
    # down is much thinner than its box (measured: 8.5% of OBB pairs are spurious)
    flat_shape = np.repeat(shapes_from_static(static), t - 1, axis=0)
    cm = contact_batch_shaped(flat_pos, flat_quat, flat_half, flat_shape).astype(np.float32)
    out = cm.reshape(b, t - 1, pos.shape[2], pos.shape[2])
    return torch.from_numpy(out).to(device)


def _targets(batch):
    return {k: batch[k][:, 1:] for k in ("pos", "quat", "linvel", "angvel")}


def _trim(pred):
    """forward_window predicts T steps but only the first T-1 have a target."""
    return {k: (v[:, :-1] if v.dim() > 2 and v.shape[1] > 1 else v) for k, v in pred.items()}


def evaluate(model, ds: ShardDataset, sigma, device: str, batch_size: int = 16,
             gamma: float = 0.85, n_batches: int = 4, seed: int = 12345,
             pos_scale: float | None = None, loss_mode: str = "clamp",
             horizon_mode: str = "gamma", horizon_scale: str = "none",
             huber_delta: float = 1.0, acted_weight: float = 20.0,
             pos_weight: float = 1.0, rot_weight: float = 0.5,
             lin_weight: float = 1.0, ang_weight: float = 0.2,
             horizon_alpha: float = 0.75, dynamic_only_loss: bool = False):
    import torch

    from vwmodel.train.losses import dynamics_loss, entity_weight_from_action

    model.eval()
    rng = np.random.default_rng(seed)
    rows = []
    with torch.no_grad():
        for _ in range(n_batches):
            batch = {k: v.to(device) for k, v in next_batch(ds, batch_size, rng).items()}
            pred = _trim(model.forward_window(batch))
            loss_mask = batch["entity_mask"]
            if dynamic_only_loss:
                loss_mask = loss_mask & (batch["static"][..., schema.S_TYPE.start] > 0.5)
            loss, terms = dynamics_loss(pred, _targets(batch), loss_mask, sigma,
                                        gamma, pos_scale=pos_scale,
                                        entity_weight=entity_weight_from_action(
                                            batch.get("action"), acted=acted_weight),
                                        loss_mode=loss_mode, horizon_mode=horizon_mode,
                                        horizon_scale=horizon_scale,
                                        huber_delta=huber_delta,
                                        horizon_alpha=horizon_alpha,
                                        weights=dict(pos=pos_weight, rot=rot_weight,
                                                     lin=lin_weight, ang=ang_weight))
            terms["loss"] = float(loss)
            rows.append(terms)
    model.train()
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}


def train_stage1(root: str, out_dir: str, steps: int = 2000, batch_size: int = 16,
                 window: int = 16, lr: float = 3e-4, weight_decay: float = 1e-4,
                 d: int = 128, layers: int = 4, heads: int = 8, inducing: int = 32,
                 contact_weight: float = 0.02, pen_weight: float = 0.05,
                 gamma: float = 0.85, device: str | None = None, seed: int = 0,
                 log_every: int = 20, save_every: int = 500, contact_head: bool = True,
                 gravity_prior: bool = False, stride: int = 1, action_scale: float = 1.0,
                 action_prior: bool = False, contact_force_gate: bool = False,
                 rest_start_p: float = 0.0,
                 acc_weight: float = 0.0, acted_weight: float = 20.0,
                 loss_mode: str = "clamp", horizon_mode: str = "gamma",
                 horizon_scale: str = "none", huber_delta: float = 1.0,
                 pos_weight: float = 1.0, rot_weight: float = 0.5,
                 lin_weight: float = 1.0, ang_weight: float = 0.2,
                 horizon_alpha: float = 0.75, use_geom: bool = False):
    import torch

    from vwmodel.models.world_model import WorldModel
    from vwmodel.train.losses import (acted_dv_loss, contact_loss, dynamics_loss,
                                      entity_weight_from_action, penetration_loss)

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tr = build_dataset(root, window, "train", stride, rest_start_p)
    va = build_dataset(root, window, "val", stride)
    model = WorldModel(d=d, layers=layers, heads=heads, inducing=inducing,
                       contact_head=contact_head, gravity_prior=gravity_prior,
                       action_scale=action_scale, action_prior=action_prior,
                       contact_force_gate=contact_force_gate,
                       use_geom=use_geom).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(steps, 1), eta_min=lr * 0.1)
    sigma = torch.tensor(tr.sigma, dtype=torch.float32)
    # a k-frame step moves k times further, so the position loss scale follows the stride
    pos_scale = (getattr(tr, "sigma_pos_inc", None) or 0.0085) * getattr(tr, "stride", 1)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    history = {"steps": [], "train": [], "val": []}
    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        batch = {k: v.to(device) for k, v in next_batch(tr, batch_size, rng).items()}
        pred = _trim(model.forward_window(batch))
        loss, terms = dynamics_loss(pred, _targets(batch), batch["entity_mask"], sigma,
                                    gamma=gamma, pos_scale=pos_scale,
                                    entity_weight=entity_weight_from_action(
                                        batch.get("action"), acted=acted_weight),
                                    loss_mode=loss_mode, horizon_mode=horizon_mode,
                                    horizon_scale=horizon_scale, huber_delta=huber_delta,
                                    horizon_alpha=horizon_alpha,
                                    weights=dict(pos=pos_weight, rot=rot_weight,
                                                 lin=lin_weight, ang=ang_weight))
        if acc_weight > 0:
            al, av = acted_dv_loss(pred, _targets(batch), batch)
            loss = loss + acc_weight * al
            terms["acc"] = av
        if contact_head:
            cl, cv = contact_loss(pred, contact_targets(batch, device), batch["entity_mask"])
            loss = loss + contact_weight * cl
            terms["contact"] = cv
        if pen_weight > 0:
            pl, pv = penetration_loss(pred, batch["static"], batch["entity_mask"])
            loss = loss + pen_weight * pl
            terms["pen"] = pv
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % log_every == 0:
            vloss = evaluate(model, va, sigma, device, batch_size, gamma,
                             pos_scale=pos_scale, loss_mode=loss_mode,
                             horizon_mode=horizon_mode, horizon_scale=horizon_scale,
                             huber_delta=huber_delta, acted_weight=acted_weight,
                             pos_weight=pos_weight, rot_weight=rot_weight,
                             lin_weight=lin_weight, ang_weight=ang_weight,
                             horizon_alpha=horizon_alpha)
            history["steps"].append(step)
            history["train"].append({k: round(float(v), 5) for k, v in terms.items()})
            history["val"].append({k: round(v, 5) for k, v in vloss.items()})
            print("[%4d] loss=%.4f %s | val=%s (%.0fs)" % (
                step, float(loss.detach()), {k: round(float(v), 3) for k, v in terms.items()},
                {k: round(float(v), 4) for k, v in vloss.items()}, time.time() - t0), flush=True)
            (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
        if save_every and step % save_every == 0:
            torch.save({"model": model.state_dict(),
                        "cfg": dict(d=d, layers=layers, heads=heads, inducing=inducing,
                                    window=window, gravity_prior=gravity_prior,
                                    action_scale=action_scale, action_prior=action_prior,
                                    contact_force_gate=contact_force_gate,
                                    use_geom=use_geom, stride=stride)},
                       out / "ckpt_last.pt")
    torch.save({"model": model.state_dict(),
                "cfg": dict(d=d, layers=layers, heads=heads, inducing=inducing, window=window,
                            gravity_prior=gravity_prior, action_scale=action_scale,
                            action_prior=action_prior,
                            contact_force_gate=contact_force_gate,
                            use_geom=use_geom, stride=stride)},
               out / "ckpt_final.pt")
    (out / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    return {"model": model, "history": history}


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/shards")
    ap.add_argument("--out", default="runs/stage1")
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default=None)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--gamma", type=float, default=0.85)
    ap.add_argument("--no-contact", action="store_true")
    ap.add_argument("--gravity-prior", action="store_true")
    ap.add_argument("--action-prior", action="store_true")
    ap.add_argument("--contact-force-gate", action="store_true")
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
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args(argv)
    train_stage1(root=a.root, out_dir=a.out, steps=a.steps, batch_size=a.batch_size,
                 window=a.window, lr=a.lr, device=a.device, log_every=a.log_every,
                 save_every=a.save_every, gamma=a.gamma, contact_head=not a.no_contact,
                 gravity_prior=a.gravity_prior, d=a.d, layers=a.layers, heads=a.heads,
                 stride=a.stride, action_prior=a.action_prior,
                 rest_start_p=a.rest_start_p, acc_weight=a.acc_weight,
                 acted_weight=a.acted_weight, loss_mode=a.loss_mode,
                 horizon_mode=a.horizon_mode, horizon_scale=a.horizon_scale,
                 huber_delta=a.huber_delta, horizon_alpha=a.horizon_alpha,
                 contact_force_gate=a.contact_force_gate, use_geom=a.geom)


if __name__ == "__main__":
    main()
