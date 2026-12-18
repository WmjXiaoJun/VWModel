"""Quaternion / rotation helpers (numpy).  Kept dependency free on purpose:
the same conventions must be reproduced in torch (see models/integrator.py).
"""
from __future__ import annotations

import numpy as np


def quat_normalize(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(n, 1e-12)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_conj(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:] *= -1.0
    return out


def quat_to_matrix(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    m = np.empty(q.shape[:-1] + (3, 3), q.dtype)
    m[..., 0, 0] = 1 - 2 * (y * y + z * z)
    m[..., 0, 1] = 2 * (x * y - w * z)
    m[..., 0, 2] = 2 * (x * z + w * y)
    m[..., 1, 0] = 2 * (x * y + w * z)
    m[..., 1, 1] = 1 - 2 * (x * x + z * z)
    m[..., 1, 2] = 2 * (y * z - w * x)
    m[..., 2, 0] = 2 * (x * z - w * y)
    m[..., 2, 1] = 2 * (y * z + w * x)
    m[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return m


def matrix_to_quat(m: np.ndarray) -> np.ndarray:
    """Robust (Shepperd) matrix -> quaternion, vectorised over leading dims."""
    m = np.asarray(m, np.float64)
    tr = m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]
    q = np.zeros(m.shape[:-2] + (4,), np.float64)
    # diagonal-dominant branch selection
    d = np.stack([tr, m[..., 0, 0], m[..., 1, 1], m[..., 2, 2]], axis=-1)
    branch = np.argmax(d, axis=-1)
    for b, mask in enumerate([branch == 0, branch == 1, branch == 2, branch == 3]):
        if not np.any(mask):
            continue
        mm = m[mask]
        if b == 0:
            s = np.sqrt(np.maximum(1.0 + tr[mask], 1e-12)) * 2.0
            w = 0.25 * s
            x = (mm[..., 2, 1] - mm[..., 1, 2]) / s
            y = (mm[..., 0, 2] - mm[..., 2, 0]) / s
            z = (mm[..., 1, 0] - mm[..., 0, 1]) / s
        elif b == 1:
            s = np.sqrt(np.maximum(1.0 + mm[..., 0, 0] - mm[..., 1, 1] - mm[..., 2, 2], 1e-12)) * 2.0
            w = (mm[..., 2, 1] - mm[..., 1, 2]) / s
            x = 0.25 * s
            y = (mm[..., 0, 1] + mm[..., 1, 0]) / s
            z = (mm[..., 0, 2] + mm[..., 2, 0]) / s
        elif b == 2:
            s = np.sqrt(np.maximum(1.0 + mm[..., 1, 1] - mm[..., 0, 0] - mm[..., 2, 2], 1e-12)) * 2.0
            w = (mm[..., 0, 2] - mm[..., 2, 0]) / s
            x = (mm[..., 0, 1] + mm[..., 1, 0]) / s
            y = 0.25 * s
            z = (mm[..., 1, 2] + mm[..., 2, 1]) / s
        else:
            s = np.sqrt(np.maximum(1.0 + mm[..., 2, 2] - mm[..., 0, 0] - mm[..., 1, 1], 1e-12)) * 2.0
            w = (mm[..., 1, 0] - mm[..., 0, 1]) / s
            x = (mm[..., 0, 2] + mm[..., 2, 0]) / s
            y = (mm[..., 1, 2] + mm[..., 2, 1]) / s
            z = 0.25 * s
        q[mask] = np.stack([w, x, y, z], axis=-1)
    return quat_normalize(q).astype(np.float32)


def quat_exp(rotvec: np.ndarray) -> np.ndarray:
    """Rotation-vector (axis*angle) -> unit quaternion."""
    rotvec = np.asarray(rotvec, np.float64)
    theta = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    half = 0.5 * theta
    small = theta < 1e-8
    sin_half = np.where(small, 0.5 * theta, np.sin(half))
    k = np.where(small, 1.0, sin_half / np.maximum(theta, 1e-12))
    q = np.concatenate([np.cos(half), rotvec * k], axis=-1)
    return quat_normalize(q)


def quat_log(q: np.ndarray) -> np.ndarray:
    """Unit quaternion -> rotation-vector, choosing the short arc."""
    q = quat_normalize(np.asarray(q, np.float64))
    sign = np.where(q[..., :1] < 0, -1.0, 1.0)
    q = q * sign
    w = np.clip(q[..., 0], -1.0, 1.0)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(s, w[..., None])
    scale = np.where(s < 1e-9, 2.0, angle / np.maximum(s, 1e-12))
    return v * scale


def geodesic_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Sign-invariant rotation angle in radians."""
    d = np.abs(np.sum(quat_normalize(a) * quat_normalize(b), axis=-1))
    return 2.0 * np.arccos(np.clip(d, 0.0, 1.0))


def quat_to_rot6d(q: np.ndarray) -> np.ndarray:
    m = quat_to_matrix(q)
    return np.concatenate([m[..., :, 0], m[..., :, 1]], axis=-1)


def angular_velocity(q0: np.ndarray, q1: np.ndarray, dt: float) -> np.ndarray:
    rel = quat_mul(quat_conj(quat_normalize(q0)), quat_normalize(q1))
    return quat_log(rel) / dt
