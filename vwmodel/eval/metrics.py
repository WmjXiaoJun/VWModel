"""Evaluation metrics (design doc 9.1)."""
from __future__ import annotations

import numpy as np

from vwmodel import geom, schema


def _mask_for(mask: np.ndarray, err: np.ndarray) -> np.ndarray:
    """Broadcast an entity mask [..., N] to the error shape, inserting time axes."""
    m = np.asarray(mask)
    while m.ndim < err.ndim:
        m = np.expand_dims(m, axis=-2)
    return np.broadcast_to(m, err.shape)


def _masked(err: np.ndarray, mask: np.ndarray) -> float:
    m = _mask_for(mask, err).astype(np.float64)
    return float((err * m).sum() / max(m.sum(), 1.0))


def mpjpe_m(pred_pos, gt_pos, mask) -> float:
    err = np.linalg.norm(pred_pos - gt_pos, axis=-1)
    return _masked(err, mask)


def rot_error_deg(pred_quat, gt_quat, mask) -> float:
    ang = geom.geodesic_angle(pred_quat, gt_quat)
    return _masked(ang, mask) * 180.0 / np.pi


def vel_error(pred_v, gt_v, mask) -> float:
    err = np.linalg.norm(pred_v - gt_v, axis=-1)
    return _masked(err, mask)


def penetration_rate(pos, static, mask) -> float:
    half = static[..., schema.S_HALF] * schema.HALF_SCALE
    bottom = pos[..., 2] - half[..., 2]
    return float((bottom < -0.02).mean())


def contact_f1(pred_logit, gt_contact, mask, thr: float = 0.0) -> float:
    p = np.asarray(pred_logit) > thr
    g = np.asarray(gt_contact).astype(bool)
    n = p.shape[-1]
    off_diag = ~np.eye(n, dtype=bool)
    valid = (np.asarray(mask)[..., :, None] & np.asarray(mask)[..., None, :]) & off_diag
    p = p & valid
    g = g & valid
    tp = float((p & g).sum())
    fp = float((p & ~g).sum())
    fn = float((~p & g).sum())
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return 2 * prec * rec / max(prec + rec, 1e-9)
