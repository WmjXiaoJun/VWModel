"""Free-running rollout evaluation (design doc 9.1).

Everything here uses teacher_prob = 0: no ground truth is ever fed back, so the
numbers are the ones that may be quoted externally.
"""
from __future__ import annotations

import numpy as np
import torch

from vwmodel import schema
from vwmodel.data.dataset import ShardDataset, collate
from vwmodel.eval.metrics import contact_f1, mpjpe_m, rot_error_deg, vel_error


def make_batches(ds: ShardDataset, horizon: int, batch_size: int, n_batches: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    for _ in range(n_batches):
        idx = rng.integers(0, len(ds), size=batch_size)
        yield collate([ds.sample(int(i), horizon) for i in idx])


@torch.no_grad()
def rollout_metrics(model, ds: ShardDataset, horizon: int = 60, batch_size: int = 16,
                    n_batches: int = 4, device: str = "cpu", seed: int = 0,
                    stable_threshold: float = 0.10) -> dict:
    """Returns per-step and aggregate metrics for a free rollout of length horizon."""
    model.eval()
    per_step_pos, per_step_rot, per_step_vel, per_step_contact = [], [], [], []
    for batch in make_batches(ds, horizon, batch_size, n_batches, seed):
        batch = {k: v.to(device) for k, v in batch.items()}
        pred = model.rollout(batch, horizon, teacher_prob=0.0)
        mask = batch["entity_mask"].cpu().numpy()
        gt = {k: batch[k][:, 1:horizon + 1].cpu().numpy()
              for k in ("pos", "quat", "linvel", "angvel")}
        pp = pred["pos"].cpu().numpy()
        pq = pred["quat"].cpu().numpy()
        pv = pred["linvel"].cpu().numpy()
        per_step_pos.append([mpjpe_m(pp[:, k], gt["pos"][:, k], mask) for k in range(horizon)])
        per_step_rot.append([rot_error_deg(pq[:, k], gt["quat"][:, k], mask) for k in range(horizon)])
        per_step_vel.append([vel_error(pv[:, k], gt["linvel"][:, k], mask) for k in range(horizon)])
        if "contact_logit" in pred:
            from vwmodel.factory.contact_label import contact_batch_shaped, shapes_from_static
            half = batch["static"][:, :, schema.S_HALF].detach().cpu().numpy() * schema.HALF_SCALE
            gt_pos = gt["pos"]
            gt_quat = gt["quat"]
            b, h = gt_pos.shape[:2]
            shape = np.repeat(shapes_from_static(batch["static"].detach().cpu().numpy()), h, axis=0)
            cm = contact_batch_shaped(gt_pos.reshape(b * h, gt_pos.shape[2], 3),
                                      gt_quat.reshape(b * h, gt_quat.shape[2], 4),
                                      np.repeat(half, h, axis=0), shape)
            cm = cm.reshape(b, h, gt_pos.shape[2], gt_pos.shape[2])
            # Accumulate every batch and every rollout step.  The old code
            # appended an empty list, then overwrote a scalar with the *last*
            # batch's first 5 steps, so contact F1 was not a rollout metric.
            per_step_contact.append([
                contact_f1(pred["contact_logit"][:, k].cpu().numpy(), cm[:, k], mask)
                for k in range(h)])
    pos = np.mean(per_step_pos, axis=0)
    rot = np.mean(per_step_rot, axis=0)
    vel = np.mean(per_step_vel, axis=0)
    stable = int(np.argmax(pos > stable_threshold)) if (pos > stable_threshold).any() else horizon
    cf1 = float(np.mean(per_step_contact)) if per_step_contact else float("nan")
    return {
        "contact_f1": cf1,
        "horizon": horizon,
        "mpjpe_m": pos.tolist(),
        "rot_deg": rot.tolist(),
        "vel_err": vel.tolist(),
        "mpjpe@": {f"h{k}": float(pos[min(k, horizon) - 1]) for k in (1, 6, 24, 60, 120)
                   if k <= horizon},
        "rot@h60": float(rot[min(59, horizon - 1)]),
        "stable_horizon": stable,
    }


@torch.no_grad()
def single_step_metrics(model, ds: ShardDataset, batch_size: int = 16, n_batches: int = 4,
                        device: str = "cpu", seed: int = 0) -> dict:
    """Teacher-forced one step error in millimetres / degrees."""
    model.eval()
    rng = np.random.default_rng(seed)
    pos_err, rot_err, vel_err = [], [], []
    for _ in range(n_batches):
        idx = rng.integers(0, len(ds), size=batch_size)
        batch = collate([ds.sample(int(i), 1) for i in idx])
        batch = {k: v.to(device) for k, v in batch.items()}
        pred = model.forward_window(batch)
        mask = batch["entity_mask"].cpu().numpy()
        gt_pos = batch["pos"][:, 1].cpu().numpy()
        pos_err.append(mpjpe_m(pred["pos"][:, 0].cpu().numpy(), gt_pos, mask) * 1000.0)
        rot_err.append(rot_error_deg(pred["quat"][:, 0].cpu().numpy(),
                                     batch["quat"][:, 1].cpu().numpy(), mask))
        vel_err.append(vel_error(pred["linvel"][:, 0].cpu().numpy(),
                                 batch["linvel"][:, 1].cpu().numpy(), mask))
    return {"mpjpe_mm": float(np.mean(pos_err)), "rot_deg": float(np.mean(rot_err)),
            "vel_err": float(np.mean(vel_err))}
