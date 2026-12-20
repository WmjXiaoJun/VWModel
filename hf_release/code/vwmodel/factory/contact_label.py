"""Geometric contact labels.

Blender's rigid body API exposes no contact manifold, so contacts are derived
from the exported trajectories with a separating-axis test on oriented boxes.
Spheres and cylinders are approximated by their bounding boxes, which is fine
for a label with a 2 cm tolerance (see design doc 5.3).
"""
from __future__ import annotations

import numpy as np

from vwmodel import geom, schema

DEFAULT_TOL = 0.02


def _pair_indices(n: int):
    iu, ju = np.triu_indices(n, k=1)
    return iu, ju


def contact_matrix(pos: np.ndarray, quat: np.ndarray, half: np.ndarray,
                   tol: float = DEFAULT_TOL, mask: np.ndarray | None = None) -> np.ndarray:
    """pos [N,3], quat [N,4] wxyz, half [N,3] -> bool [N,N]."""
    n = pos.shape[0]
    out = np.zeros((n, n), bool)
    if n < 2:
        return out
    iu, ju = _pair_indices(n)
    if mask is not None:
        keep = mask[iu] & mask[ju]
        iu, ju = iu[keep], ju[keep]
    if iu.size == 0:
        return out

    ri = geom.quat_to_matrix(quat[iu])
    rj = geom.quat_to_matrix(quat[ju])
    t = pos[ju] - pos[iu]

    axes_a = np.stack([ri[:, :, k] for k in range(3)], axis=1)
    axes_b = np.stack([rj[:, :, k] for k in range(3)], axis=1)
    cross = np.stack([np.cross(axes_a[:, u], axes_b[:, v]) for u in range(3) for v in range(3)], axis=1)
    axes = np.concatenate([axes_a, axes_b, cross], axis=1)          # [P,15,3]

    tdot = np.abs(np.einsum("pk,pjk->pj", t, axes))
    d_a = np.abs(np.einsum("pjk,puk->pju", axes, axes_a))          # [P,15,3]
    d_b = np.abs(np.einsum("pjk,puk->pju", axes, axes_b))
    r_a = np.einsum("pju,pu->pj", d_a, half[iu])
    r_b = np.einsum("pju,pu->pj", d_b, half[ju])

    overlap = np.all(tdot <= r_a + r_b + tol, axis=1)
    out[iu[overlap], ju[overlap]] = True
    out[ju[overlap], iu[overlap]] = True
    return out


def contact_batch(pos: np.ndarray, quat: np.ndarray, half: np.ndarray,
                  tol: float = DEFAULT_TOL) -> np.ndarray:
    """Batched OBB overlap: pos [F,N,3], quat [F,N,4], half [N,3] or [F,N,3] -> [F,N,N]."""
    f, n = pos.shape[0], pos.shape[1]
    out = np.zeros((f, n, n), bool)
    if n < 2:
        return out
    iu, ju = _pair_indices(n)
    ri = geom.quat_to_matrix(quat[:, iu])            # [F,P,3,3]
    rj = geom.quat_to_matrix(quat[:, ju])
    t = pos[:, ju] - pos[:, iu]                      # [F,P,3]
    axes_a = np.stack([ri[..., k] for k in range(3)], axis=2)   # [F,P,3,3]
    axes_b = np.stack([rj[..., k] for k in range(3)], axis=2)
    cross = np.stack([np.cross(axes_a[:, :, u], axes_b[:, :, v])
                      for u in range(3) for v in range(3)], axis=2)   # [F,P,9,3]
    axes = np.concatenate([axes_a, axes_b, cross], axis=2)      # [F,P,15,3]
    tdot = np.abs(np.einsum("fpk,fpjk->fpj", t, axes))
    d_a = np.abs(np.einsum("fpjk,fpuk->fpju", axes, axes_a))
    d_b = np.abs(np.einsum("fpjk,fpuk->fpju", axes, axes_b))
    h = np.broadcast_to(half, (f, n, 3)) if half.ndim == 2 else half
    r_a = np.einsum("fpju,fpu->fpj", d_a, h[:, iu])
    r_b = np.einsum("fpju,fpu->fpj", d_b, h[:, ju])
    ov = np.all(tdot <= r_a + r_b + tol, axis=2)     # [F,P]
    fi, pi = np.nonzero(ov)
    out[fi, iu[pi], ju[pi]] = True
    out[fi, ju[pi], iu[pi]] = True
    return out


def contacts_from_traj(pos: np.ndarray, quat: np.ndarray, static: np.ndarray,
                       mask: np.ndarray | None = None, tol: float = DEFAULT_TOL) -> np.ndarray:
    """pos [T,N,3], quat [T,N,4], static [N,14] -> bool [T,N,N]."""
    half = static[:, schema.S_HALF].astype(np.float64) * schema.HALF_SCALE
    t_len = pos.shape[0]
    out = np.zeros((t_len, pos.shape[1], pos.shape[1]), bool)
    for t in range(t_len):
        m = mask[t] if mask is not None else None
        out[t] = contact_matrix(pos[t].astype(np.float64), quat[t].astype(np.float64), half, tol, m)
    return out

# ------------------------------------------------------- shape-aware labels --
# The OBB test above treats every body as a box.  A sphere therefore occupies
# its bounding cube (false contacts at the corners) and a capsule lying down
# occupies a box far fatter than the capsule itself.  The functions below use
# the real "core segment + radius" model of each primitive instead.


def _closest_on_segment(p, a, b):
    """Closest point to p on segment ab.  p,a,b: [P,3]."""
    ab = b - a
    denom = (ab * ab).sum(-1, keepdims=True)
    t = ((p - a) * ab).sum(-1, keepdims=True) / np.clip(denom, 1e-12, None)
    t = np.clip(t, 0.0, 1.0)
    return a + t * ab


def _seg_seg_dist(a0, a1, b0, b1, iters: int = 24):
    """Distance between segments, by alternating projection (vectorised)."""
    p = 0.5 * (a0 + a1)
    q = 0.5 * (b0 + b1)
    for _ in range(iters):
        q = _closest_on_segment(p, b0, b1)
        p = _closest_on_segment(q, a0, a1)
    return np.linalg.norm(p - q, axis=-1)


def _point_box_dist(p, c, rot, half):
    """Distance from points p to an OBB (0 inside). p: [P,3], rot: [P,3,3]."""
    local = np.einsum("pji,pj->pi", rot, p - c)      # rot^T (p - c)
    clamped = np.clip(local, -half, half)
    return np.linalg.norm(local - clamped, axis=-1)


def _core_segment(pos, quat, half, shape):
    """Shape -> (segment start, segment end, radius)."""
    rot = geom.quat_to_matrix(quat)                      # [P,3,3]
    axis_z = rot[:, :, 2]                                # local z
    r = half[:, 0]
    ext = np.zeros_like(half)
    ext[:, 2] = np.where(shape == 3, np.maximum(half[:, 2] - r, 0.0), 0.0)  # capsule
    ext[:, 2] = np.where(shape == 2, half[:, 2], ext[:, 2])                 # cylinder
    start = pos - axis_z * ext[:, 2:3]
    end = pos + axis_z * ext[:, 2:3]
    start = np.where(shape[:, None] == 1, pos, start)   # sphere: point core
    end = np.where(shape[:, None] == 1, pos, end)
    radius = np.where(shape == 0, 0.0, r)               # box: no radius
    return start, end, radius



def _min_dist_to_boxes(points, centers, rots, halfs):
    """min over sample points of distance to each OBB. points: [P,K,3]."""
    best = None
    for k in range(points.shape[1]):
        d = _point_box_dist(points[:, k], centers, rots, halfs)
        best = d if best is None else np.minimum(best, d)
    return best

def contact_batch_shaped(pos, quat, half, shape, tol: float = DEFAULT_TOL):
    """Shape-aware contacts.  pos/quat [F,N,3|4], half [F,N,3], shape [F,N] int.

    Round bodies use their core segment; box-box keeps the exact OBB test.
    """
    f, n = pos.shape[0], pos.shape[1]
    out = np.zeros((f, n, n), bool)
    if n < 2:
        return out
    iu, ju = _pair_indices(n)
    r_all = [geom.quat_to_matrix(quat[:, k]) for k in range(n)]
    rot = np.stack(r_all, axis=1)                        # [F,N,3,3]
    hz = half[:, :, 2:3]
    axis_z = rot[..., 2]                                  # [F,N,3]
    r = half[:, :, 0:1]
    ext = np.zeros_like(hz)
    ext = np.where((shape == 3)[..., None], np.maximum(hz - r, 0.0), ext)
    ext = np.where((shape == 2)[..., None], hz, ext)
    starts = pos - axis_z * ext
    ends = pos + axis_z * ext
    radius = np.where(shape == 0, 0.0, half[:, :, 0])
    round_i = shape[:, iu] > 0
    round_j = shape[:, ju] > 0
    any_round = round_i | round_j
    # --- round pairs: core-segment distance minus both radii
    if any_round.any():
        fi, pi = np.nonzero(any_round)
        a0, a1 = starts[fi, iu[pi]], ends[fi, iu[pi]]
        b0, b1 = starts[fi, ju[pi]], ends[fi, ju[pi]]
        ri = radius[fi, iu[pi]]
        rj = radius[fi, ju[pi]]
        dist = np.full(len(fi), 1e9)
        # round vs round: core-segment distance minus both radii
        rr = (ri > 0) & (rj > 0)
        if rr.any():
            dist[rr] = _seg_seg_dist(a0[rr], a1[rr], b0[rr], b1[rr]) - ri[rr] - rj[rr]
        # round vs box: sample the round core, distance to the OBB, minus radius
        rb = (ri > 0) & (rj == 0)
        if rb.any():
            pts = a0[rb][:, None] + (np.linspace(0.0, 1.0, 5)[None, :, None]
                                     * (a1[rb] - a0[rb])[:, None])
            dist[rb] = _min_dist_to_boxes(pts, b0[rb], rot[fi[rb], ju[pi[rb]]],
                                          half[fi[rb], ju[pi[rb]]]) - ri[rb]
        br = (ri == 0) & (rj > 0)
        if br.any():
            pts = b0[br][:, None] + (np.linspace(0.0, 1.0, 5)[None, :, None]
                                     * (b1[br] - b0[br])[:, None])
            dist[br] = _min_dist_to_boxes(pts, a0[br], rot[fi[br], iu[pi[br]]],
                                          half[fi[br], iu[pi[br]]]) - rj[br]
        hit = dist <= tol
        out[fi[hit], iu[pi[hit]], ju[pi[hit]]] = True
        out[fi[hit], ju[pi[hit]], iu[pi[hit]]] = True
    # --- box pairs: exact SAT (reuse the OBB routine on the box subset)
    box_pair = ~any_round
    if box_pair.any():
        fi, pi = np.nonzero(box_pair)
        a_half = half[fi, iu[pi]]
        b_half = half[fi, ju[pi]]
        a_rot = rot[fi, iu[pi]]
        b_rot = rot[fi, ju[pi]]
        t = pos[fi, ju[pi]] - pos[fi, iu[pi]]
        axes_a = np.stack([a_rot[:, :, k] for k in range(3)], axis=1)
        axes_b = np.stack([b_rot[:, :, k] for k in range(3)], axis=1)
        cross = np.stack([np.cross(axes_a[:, u], axes_b[:, v])
                          for u in range(3) for v in range(3)], axis=1)
        axes = np.concatenate([axes_a, axes_b, cross], axis=1)
        tdot = np.abs(np.einsum("pk,pjk->pj", t, axes))
        d_a = np.abs(np.einsum("pjk,puk->pju", axes, axes_a))
        d_b = np.abs(np.einsum("pjk,puk->pju", axes, axes_b))
        r_a = np.einsum("pju,pu->pj", d_a, a_half)
        r_b = np.einsum("pju,pu->pj", d_b, b_half)
        ov = np.all(tdot <= r_a + r_b + tol, axis=1)
        out[fi[ov], iu[pi[ov]], ju[pi[ov]]] = True
        out[fi[ov], ju[pi[ov]], iu[pi[ov]]] = True
    return out


def shapes_from_static(static: np.ndarray) -> np.ndarray:
    """[..., 14|15] static -> argmax over the shape one-hot."""
    return np.argmax(static[..., schema.S_SHAPE], axis=-1).astype(np.int64)
