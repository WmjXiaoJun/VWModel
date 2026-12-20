"""Differentiable contact impulse projection (prototype).

The world model predicts a *free-flight* velocity change; a real simulator then
resolves contacts.  This is the missing second half: given the predicted contact
set it computes post-impact velocities with sequential impulses (Coulomb
friction included), unrolled so gradients flow through the iterations.

Scope: linear impulses, centre-to-centre normals for body pairs and a plane for
the ground.  Rotational response needs an inertia tensor the entity vector does
not carry yet.
"""
from __future__ import annotations

import torch


def resolve_contacts(pos, vel, mass, pairs, mask_pair, ground_mask=None, dynamic_mask=None,
                     gravity_dt: float = 0.0, iterations: int = 4,
                     friction: float = 0.5, restitution: float = 0.0,
                     normal_eps: float = 1e-6):
    """Project velocities so contacts stop approaching and the ground supports.

    pos, vel: [B,N,3]; mass: [B,N]; pairs: [B,P,2]; mask_pair: [B,P] bool;
    ground_mask: [B,N] bool (body resting on the floor).
    """
    b, n, _ = pos.shape
    v = vel.reshape(b * n, 3).clone()
    if gravity_dt:
        v = v + torch.tensor([0.0, 0.0, -9.81 * gravity_dt], device=v.device)

    if pairs.numel() and mask_pair.any():
        ii = pairs[..., 0].long()
        jj = pairs[..., 1].long()
        base = torch.arange(b, device=pos.device).view(b, 1) * n
        ii_f = (base + ii).reshape(-1)
        jj_f = (base + jj).reshape(-1)
        d = (torch.gather(pos, 1, jj.unsqueeze(-1).expand(-1, -1, 3))
             - torch.gather(pos, 1, ii.unsqueeze(-1).expand(-1, -1, 3)))
        normal = d / d.norm(dim=-1, keepdim=True).clamp_min(normal_eps)
        mf = mask_pair.unsqueeze(-1).float()
        inv_i = (1.0 / torch.gather(mass, 1, ii).clamp_min(1e-2)) * mask_pair.float()
        inv_j = (1.0 / torch.gather(mass, 1, jj).clamp_min(1e-2)) * mask_pair.float()
        if dynamic_mask is not None:
            # a static body (wall, floor slab) has infinite mass: zero inverse mass
            inv_i = inv_i * torch.gather(dynamic_mask, 1, ii).float() * mask_pair.float()
            inv_j = inv_j * torch.gather(dynamic_mask, 1, jj).float() * mask_pair.float()
        inv_sum = (inv_i + inv_j).clamp_min(1e-6)
        normal_f, inv_sum_f, mf_f = normal.reshape(-1, 3), inv_sum.reshape(-1), mf.reshape(-1, 1)
        inv_i_f, inv_j_f = inv_i.reshape(-1, 1), inv_j.reshape(-1, 1)
        for _ in range(iterations):
            vrel = (v.index_select(0, ii_f) - v.index_select(0, jj_f)) * mf_f
            # normal points i -> j, so vrel.n > 0 means i is closing on j
            vn = (vrel * normal_f).sum(-1, keepdim=True)
            # relative-velocity change needed, split by inverse mass
            dvn = torch.clamp(vn, min=0.0) * (1.0 + restitution) * mf_f
            share_i = dvn * inv_i_f / inv_sum_f.unsqueeze(-1)
            share_j = dvn * inv_j_f / inv_sum_f.unsqueeze(-1)
            v = (v.index_add(0, ii_f, -share_i * normal_f)
                  .index_add(0, jj_f, share_j * normal_f))
            vrel = (v.index_select(0, ii_f) - v.index_select(0, jj_f)) * mf_f
            vt = vrel - (vrel * normal_f).sum(-1, keepdim=True) * normal_f
            vt_norm = vt.norm(dim=-1, keepdim=True).clamp_min(normal_eps)
            # tangential share, bounded by mu * normal share
            max_i = friction * share_i.abs().expand(-1, 3)
            ti = torch.minimum(vt * inv_i_f / inv_sum_f.unsqueeze(-1), max_i)
            tj = torch.minimum(vt * inv_j_f / inv_sum_f.unsqueeze(-1), max_i)
            v = (v.index_add(0, ii_f, -(ti / vt_norm) * vt)
                  .index_add(0, jj_f, (tj / vt_norm) * vt))

    if ground_mask is not None and ground_mask.any():
        g = ground_mask.reshape(-1)
        idx = g.nonzero().squeeze(-1)
        if idx.numel():
            for _ in range(iterations):
                # velocity units throughout: the support impulse cancels downward
                # velocity, friction then removes at most mu times that much
                vz = v.index_select(0, idx)[:, 2]
                dvz = torch.clamp(-vz, min=0.0) * (1.0 + restitution)
                v = v.index_add(0, idx, torch.stack(
                    [torch.zeros_like(dvz), torch.zeros_like(dvz), dvz], dim=-1))
                vxy = v.index_select(0, idx).clone()
                vxy[:, 2] = 0.0
                speed = vxy.norm(dim=-1, keepdim=True).clamp_min(normal_eps)
                dv_t = torch.minimum(speed, friction * dvz.unsqueeze(-1))
                v = v.index_add(0, idx, -(dv_t / speed) * vxy)
    return v.reshape(b, n, 3)
