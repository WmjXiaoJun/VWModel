"""Differentiable rigid-body integrator (torch).

The network predicts velocity increments only; kinematics is analytic. That
keeps long rollouts stable and gives dv/dw a physical meaning (force / mass).
"""
from __future__ import annotations

import torch


def quat_normalize(q: torch.Tensor) -> torch.Tensor:
    return q / q.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_to_matrix(q: torch.Tensor) -> torch.Tensor:
    q = quat_normalize(q)
    w, x, y, z = q.unbind(-1)
    m = torch.stack([
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ], dim=-1)
    return m.reshape(q.shape[:-1] + (3, 3))


def quat_to_rot6d(q: torch.Tensor) -> torch.Tensor:
    m = quat_to_matrix(q)
    return torch.cat([m[..., :, 0], m[..., :, 1]], dim=-1)


def rot6d_to_matrix(r: torch.Tensor) -> torch.Tensor:
    a1, a2 = r[..., :3], r[..., 3:]
    b1 = a1 / a1.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    b2 = a2 - (b1 * a2).sum(-1, keepdim=True) * b1
    b2 = b2 / b2.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)


def matrix_to_quat(m: torch.Tensor) -> torch.Tensor:
    """Differentiable-enough conversion via the trace branch (used at rollout)."""
    m00, m01, m02 = m[..., 0, 0], m[..., 0, 1], m[..., 0, 2]
    m10, m11, m12 = m[..., 1, 0], m[..., 1, 1], m[..., 1, 2]
    m20, m21, m22 = m[..., 2, 0], m[..., 2, 1], m[..., 2, 2]
    tr = m00 + m11 + m22
    s = torch.sqrt((tr + 1.0).clamp_min(1e-9)) * 2.0
    w = 0.25 * s
    x = (m21 - m12) / s
    y = (m02 - m20) / s
    z = (m10 - m01) / s
    q = torch.stack([w, x, y, z], dim=-1)
    return quat_normalize(q)


def quat_exp(rotvec: torch.Tensor) -> torch.Tensor:
    theta = rotvec.norm(dim=-1, keepdim=True).clamp_min(1e-9)
    half = 0.5 * theta
    sin_half = torch.sin(half)
    k = sin_half / theta
    q = torch.cat([torch.cos(half), rotvec * k], dim=-1)
    return quat_normalize(q)


def integrate(pos, quat, lin, ang, dv, dw, dt):
    """Semi-implicit update: v then p, w then q (exp map, sign safe).

    dt may be a scalar or a broadcastable tensor (e.g. [B,1,1]) so that the same
    model can be trained at more than one frame stride.
    """
    if not torch.is_tensor(dt):
        dt = torch.tensor(float(dt), dtype=pos.dtype, device=pos.device)
    if dt.dim() == 1:
        dt = dt.view(-1, 1, 1)
    v_next = lin + dv
    w_next = ang + dw
    p_next = pos + lin * dt + 0.5 * dv * dt
    dq = quat_exp(w_next * dt)
    q_next = quat_normalize(quat_mul(quat, dq))
    return p_next, q_next, v_next, w_next


def geodesic_angle(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    d = (quat_normalize(a) * quat_normalize(b)).sum(-1).abs().clamp(0.0, 1.0)
    return 2.0 * torch.acos(d)
