"""Explicit support / contact geometry features for ENTIA.

The entity token only sees its own state.  This module computes a compact,
differentiable summary of each dynamic entity's nearest *static support* and
nearest *dynamic neighbour*:

    [gap, support normal (local), contact arm (local), arm x normal,
     friction, gravity . normal, relative normal speed, soft contact count]

The features are deliberately engineered from geometry that the world model
already receives (pos, quat, half extents, static type/friction, linvel,
gravity) -- no simulator contact labels are used.  ``WorldModel`` adds them
through a zero-initialised gate, so a checkpoint trained without geometry can
be warm-started exactly (output is unchanged at gate=0).

Conventions
-----------
* ``S_HALF`` is stored normalised by ``HALF_SCALE``; it is multiplied back to
  metres here.
* ``rel_w[i, j] = pos_j - pos_i``.  For a static support ``j`` we take the
  closest point on the OBB of ``j`` to the centre of ``i``; the normal points
  from that point towards ``i`` (for a box resting on a floor, +z).
* The contact arm is ``closest_point - pos_i`` in i's local frame.  Torque
  from a world-frame normal approximately uses this arm; the cross product of
  local arm and local normal is the same vector in the local frame.

The 29-D layout is exposed with slice constants for tests / diagnostics.
"""
from __future__ import annotations

import torch

from vwmodel import schema
from vwmodel.models import integrator as ig

GEOM_DIM = 29

# static-support part: 14 dims
S_GAP = 0
S_N = slice(1, 4)
S_ARM = slice(4, 7)
S_TORQUE = slice(7, 10)
S_FRICTION = 10
S_GRAV_N = 11
S_REL_VN = 12
S_COUNT = 13

# dynamic-neighbour part: 15 dims
D_GAP = 14
D_N = slice(15, 18)
D_ARM = slice(18, 21)
D_TORQUE = slice(21, 24)
D_REL_V = slice(24, 27)
D_MASS = 27
D_COUNT = 28


def _pick(t, idx):
    """Gather the selected partner along dim=2 for a [B,N,N,K] tensor."""
    return t.gather(2, idx[:, :, None, None].expand(-1, -1, -1, t.shape[-1])).squeeze(2)


def _pick_scalar(t, idx):
    return t.gather(2, idx[:, :, None]).squeeze(2)


def _nearest(gap, cand):
    g = torch.where(cand, gap, torch.full_like(gap, 1e3))
    val, idx = g.min(dim=2)
    return val, idx, cand.any(dim=2)


def pair_geometry(static, pos, quat, linvel, glob, entity_mask):
    """Return [B,N,GEOM_DIM] geometry summaries (zeros for static/padded rows)."""
    b, n = pos.shape[:2]
    device, dtype = pos.device, pos.dtype
    mask = entity_mask.bool()
    is_dyn = static[..., schema.S_TYPE.start] > 0.5
    is_static = static[..., schema.S_TYPE.start + 1] > 0.5
    half = static[..., schema.S_HALF] * schema.HALF_SCALE
    R = ig.quat_to_matrix(quat)
    Rt = R.transpose(-1, -2)

    eye = torch.eye(n, device=device, dtype=torch.bool).unsqueeze(0)
    valid_pair = mask[:, :, None] & mask[:, None, :] & (~eye)

    # ---- ordered pair geometry (computed once, shared by both sections) -----
    rel_w = pos.unsqueeze(1) - pos.unsqueeze(2)          # pos_j - pos_i
    to_i_w = -rel_w
    rel_in_j = torch.einsum("bjkl,bijl->bijk", Rt, to_i_w)
    cp_local = torch.clamp(rel_in_j, -half.unsqueeze(1), half.unsqueeze(1))
    d_local = rel_in_j - cp_local
    dist = d_local.norm(dim=-1)
    n_j = d_local / dist.clamp_min(1e-6).unsqueeze(-1)
    n_w = torch.einsum("bjkl,bijl->bijk", R, n_j)
    n_i = torch.einsum("bikl,bijl->bijk", Rt, n_w)
    r_i = (n_i.abs() * half.unsqueeze(2)).sum(-1)
    gap = dist - r_i
    cp_w = pos.unsqueeze(1) + torch.einsum("bjkl,bijl->bijk", R, cp_local)
    arm_i = torch.einsum("bikl,bijl->bijk", Rt, cp_w - pos.unsqueeze(2))
    torque = torch.cross(arm_i, n_i, dim=-1)
    lin_rel_w = linvel.unsqueeze(1) - linvel.unsqueeze(2)   # v_j - v_i
    v_rel_i = torch.einsum("bikl,bijl->bijk", Rt, lin_rel_w)

    grav = glob[:, schema.G_GRAVITY.start:schema.G_GRAVITY.stop].to(dtype)
    grav = grav / grav.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    out = torch.zeros((b, n, GEOM_DIM), device=device, dtype=dtype)

    # ---- static supports -----------------------------------------------------
    cand_s = valid_pair & is_dyn[:, :, None] & is_static[:, None, :]
    gap_s, idx_s, has_s = _nearest(gap, cand_s)
    nw_s = _pick(n_w, idx_s)
    ni_s = _pick(n_i, idx_s)
    arm_s = _pick(arm_i, idx_s)
    tau_s = _pick(torque, idx_s)
    fric = static[..., schema.S_FRICTION]
    fric_s = _pick_scalar(fric.unsqueeze(1).expand(-1, n, -1), idx_s)
    # relative normal speed: (v_j - v_i) . n ; static j has zero velocity
    vn_s = (_pick(v_rel_i, idx_s) * ni_s).sum(-1)
    gn_s = (nw_s * grav[:, None, :]).sum(-1)
    cnt_s = (torch.sigmoid((0.05 - gap) / 0.02) * cand_s.float()).sum(dim=2)
    has_s_f = (has_s & is_dyn & mask).float().unsqueeze(-1)
    sf = torch.cat([
        torch.clamp(gap_s / 0.2, -1.0, 1.0).unsqueeze(-1),
        ni_s,
        torch.clamp(arm_s * 2.0, -3.0, 3.0),
        torch.clamp(tau_s * 4.0, -3.0, 3.0),
        fric_s.unsqueeze(-1),
        torch.clamp(gn_s, -1.5, 1.5).unsqueeze(-1),
        torch.clamp(vn_s * 0.5, -3.0, 3.0).unsqueeze(-1),
        torch.clamp(cnt_s * 0.2, 0.0, 1.0).unsqueeze(-1),
    ], dim=-1)
    out[..., :14] = sf * has_s_f

    # ---- dynamic neighbours --------------------------------------------------
    cand_d = valid_pair & is_dyn[:, :, None] & is_dyn[:, None, :]
    gap_d, idx_d, has_d = _nearest(gap, cand_d)
    ni_d = _pick(n_i, idx_d)
    arm_d = _pick(arm_i, idx_d)
    tau_d = _pick(torque, idx_d)
    vd = _pick(v_rel_i, idx_d)
    mass = torch.expm1(static[..., schema.S_LOG_MASS].clamp(0.0, 1.0) * schema.MASS_LOG)
    mass_j = _pick_scalar(mass.unsqueeze(1).expand(-1, n, -1), idx_d)
    mratio = torch.log(mass_j.clamp_min(1e-3) / mass.clamp_min(1e-3)).clamp(-3.0, 3.0)
    cnt_d = (torch.sigmoid((0.05 - gap) / 0.02) * cand_d.float()).sum(dim=2)
    has_d_f = (has_d & is_dyn & mask).float().unsqueeze(-1)
    df = torch.cat([
        torch.clamp(gap_d / 0.2, -1.0, 1.0).unsqueeze(-1),
        ni_d,
        torch.clamp(arm_d * 2.0, -3.0, 3.0),
        torch.clamp(tau_d * 4.0, -3.0, 3.0),
        torch.clamp(vd, -5.0, 5.0),
        mratio.unsqueeze(-1),
        torch.clamp(cnt_d * 0.2, 0.0, 1.0).unsqueeze(-1),
    ], dim=-1)
    out[..., 14:] = df * has_d_f
    return out
