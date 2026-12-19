"""Entity-set world model: encode -> set attention -> dynamics head -> integrator."""
from __future__ import annotations

import torch
import torch.nn as nn

from vwmodel import schema
from vwmodel.models import integrator as ig
from vwmodel.models.pair_features import GEOM_DIM, pair_geometry
from vwmodel.models.set_transformer import ISAB


# Feature scales used by the optional input whitening.  Values are the
# shards_v11 statistics (pos/linvel/angvel RMS); action is in Newtons and is
# scaled to an O(10) range.  The half extents are stored /HALF_SCALE in the
# static vector; input whitening restores them to metres.
def input_scale_vector():
    s = torch.ones(schema.STATIC_DIM + 3 + 6 + 3 + 3 + schema.ACTION_DIM)
    s[schema.S_HALF] = float(schema.HALF_SCALE)
    base = schema.STATIC_DIM
    s[base:base + 3] = 1.0 / 1.8094
    s[base + 9:base + 12] = 1.0 / 1.3362
    s[base + 12:base + 15] = 1.0 / 4.0110
    s[base + 15:base + 21] = 1.0 / 20.0
    return s


class WorldModel(nn.Module):
    def __init__(self, d: int = 128, layers: int = 4, heads: int = 8, inducing: int = 32,
                 dropout: float = 0.0, contact_head: bool = True,
                 gravity_prior: bool = False, action_scale: float = 1.0,
                 action_prior: bool = False, contact_force_gate: bool = False,
                 contact_friction: bool = False, use_geom: bool = False,
                 geom_static_only: bool = False, input_norm: bool = False):
        super().__init__()
        self.gravity_prior = gravity_prior
        # forces are stored in Newtons; models trained on action-augmented data use
        # 0.01 so the channel is O(1).  Checkpoints record their own value.
        self.action_scale = float(action_scale)
        # Analytic action term: dv += F/m*dt for the bodies that receive a force.
        # The network alone reproduces only ~5% of the true velocity increment of a
        # push, so the law is supplied structurally and the network learns the rest.
        self.action_prior = bool(action_prior)
        # A pushed body that rests on something feels the contact reaction too.
        # With the plain F/m term those scenes overshoot, so the term is damped by
        # the *predicted* contact state: free bodies get the full acceleration,
        # bodies in contact get 1 - c of it (c learnable, initialised 0.5).
        self.contact_force_gate = bool(contact_force_gate)
        # Coulomb friction on sliding bodies in contact: dv = -mu * g * dt * v_hat.
        # The F/m term alone ignores the contact reaction, so pushes overshoot;
        # this decelerates instead of bluntly scaling the push down.
        self.contact_friction = bool(contact_friction)
        if contact_friction:
            self.friction_scale = nn.Parameter(torch.ones(1))
        if contact_force_gate:
            self.contact_damp = nn.Parameter(torch.tensor(0.5))
        if action_prior:
            self.action_gate = nn.Parameter(torch.ones(1))
        self.d = d
        # Explicit support/contact geometry summary.  The zero gate makes a
        # warm-start from a no-geometry checkpoint exactly equivalent at step 0.
        self.use_geom = bool(use_geom)
        self.geom_static_only = bool(geom_static_only)
        if self.use_geom:
            self.geom_nn = nn.Sequential(nn.Linear(GEOM_DIM, d), nn.GELU(), nn.Linear(d, d))
            # Zero-initialise the *output layer* instead of gating a random
            # MLP output with a zero scalar.  With gate=0 the MLP itself gets
            # no gradient and the gate moved only ~1e-3 in 100 steps (measured),
            # so geometry never activated.  A zero output layer is still an
            # exact warm-start, but its weights receive gradient from step 1.
            nn.init.zeros_(self.geom_nn[-1].weight)
            nn.init.zeros_(self.geom_nn[-1].bias)
            self.geom_gate = nn.Parameter(torch.ones(1))
        # static(14) + pos(3) + rot6d(6) + lin(3) + ang(3) + action(6)
        in_dim = schema.STATIC_DIM + 3 + 6 + 3 + 3 + schema.ACTION_DIM
        self.input_norm = bool(input_norm)
        # Non-persistent when disabled: old checkpoints have no such buffer.
        self.register_buffer("input_scale", input_scale_vector(),
                             persistent=self.input_norm)
        self.entity_in = nn.Sequential(nn.Linear(in_dim, d), nn.GELU(), nn.Linear(d, d))
        self.glob_in = nn.Sequential(nn.Linear(schema.GLOB_DIM, d), nn.GELU(), nn.Linear(d, d))
        self.layers = nn.ModuleList([ISAB(d, heads, inducing, dropout) for _ in range(layers)])
        self.norm = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, d), nn.GELU())
        self.dv = nn.Linear(d, 3)
        self.dw = nn.Linear(d, 3)
        self.contact_head = contact_head
        if contact_head:
            self.contact = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, 1))
        # the contact loss trains with pos_weight=10, which inflates predicted
        # probabilities; this scalar re-centres them (Platt scaling, fitted on the
        # train split after training: see tools/calibrate_contact.py)
        self.register_buffer("contact_bias", torch.zeros(1))

    # ------------------------------------------------------------------ core --
    def forward(self, static, pos, quat, lin, ang, action, glob, entity_mask):
        """One step. Shapes: [B,N,*] for state, returns predictions for the next step."""
        b, n = pos.shape[0], pos.shape[1]
        rot6 = ig.quat_to_rot6d(quat)
        # Action channel.  Two scalings were tried and measured:
        #   * action * 0.01            (force, tiny channel)  -> 16% of the true dv
        #   * action * dt (impulse, O(1))                     -> ~5% .. 6% after rollout
        # Neither made the model reproduce the force->acceleration law, so the
        # channel stays in force units at a per-checkpoint scale (cfg.action_scale).
        feat = torch.cat([static, pos, rot6, lin, ang, action * self.action_scale], dim=-1)
        if self.input_norm:
            feat = feat * self.input_scale
        tok = self.entity_in(feat)
        if self.use_geom:
            g_geom = pair_geometry(static, pos, quat, lin, glob, entity_mask)
            if self.geom_static_only:
                g_geom = g_geom.clone()
                g_geom[..., 14:] = 0.0
            tok = tok + self.geom_gate * self.geom_nn(g_geom)
        g = self.glob_in(glob).unsqueeze(1)
        h = torch.cat([tok, g], dim=1)
        m = torch.cat([entity_mask, torch.ones(b, 1, dtype=torch.bool, device=h.device)], dim=1)
        for layer in self.layers:
            h = layer(h, m)
        h = self.norm(h)
        e, gt = h[:, :-1], h[:, -1:]
        out = {}
        if self.contact_head:
            ei = e.unsqueeze(2)
            ej = e.unsqueeze(1)
            pair = torch.cat([ei + ej, (ei - ej).abs()], dim=-1)
            out["contact_logit"] = self.contact(pair).squeeze(-1) + self.contact_bias

        dv_net = self.dv(self.ff(e))
        # Optional analytic gravity prior, gated by the predicted contact state:
        # a free body gets g for free (kills the bias that makes rollouts drift),
        # while a body in contact must not receive it twice (the solver already
        # cancels gravity there -- measured: ungated prior made h60 45 vs 25 cm).
        if self.gravity_prior:
            dt_s = (glob[:, schema.G_DT] / 60.0).unsqueeze(-1)
            grav = (glob[:, schema.G_GRAVITY] * 9.81
                    * glob[:, schema.G_USE_GRAVITY:schema.G_USE_GRAVITY + 1] * dt_s)
            if self.contact_head:
                in_contact = (torch.sigmoid(out["contact_logit"]).amax(dim=-1) > 0.5)
                free = (~in_contact).float().unsqueeze(-1)
            else:
                free = 1.0
            dv_net = dv_net + grav[:, None, :] * free
        if self.action_prior:
            mass = torch.expm1(static[..., schema.S_LOG_MASS].clamp(0.0, 1.0) * schema.MASS_LOG)
            dt_s = (glob[:, schema.G_DT] / 60.0).view(-1, 1, 1)
            dv_act = action[..., :3] * dt_s / mass.clamp_min(1e-3).unsqueeze(-1)
            dyn = static[..., schema.S_TYPE][..., 0].clamp(0.0, 1.0).unsqueeze(-1)
            term = dv_act * dyn
            if self.contact_force_gate and "contact_logit" in out:
                p_contact = torch.sigmoid(out["contact_logit"]).amax(dim=-1, keepdim=True)
                term = term * (1.0 - torch.sigmoid(self.contact_damp) * p_contact)
            # Hard term: a fully learnable gate let the network cancel the
            # correct acceleration and drive velocities negative (measured).
            dv_net = dv_net + term
        if self.contact_friction and "contact_logit" in out:
            p_contact = torch.sigmoid(out["contact_logit"]).amax(dim=-1, keepdim=True)
            mu = static[..., schema.S_FRICTION].unsqueeze(-1) * torch.sigmoid(self.friction_scale)
            vh = torch.cat([lin[..., :2], torch.zeros_like(lin[..., 2:3])], dim=-1)
            speed = vh.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            dv_f = -mu * 9.81 * (glob[:, schema.G_DT] / 60.0).view(-1, 1, 1) * vh / speed
            dv_net = dv_net + dv_f * p_contact * (speed > 0.05).float()
        out.update({"dv": dv_net, "dw": self.dw(self.ff(e))})
        dt = (glob[:, schema.G_DT] / 60.0).to(pos.dtype)      # [B]
        p_next, q_next, v_next, w_next = ig.integrate(
            pos, quat, lin, ang, out["dv"], out["dw"], dt=dt)
        # A static body does not move.  The type one-hot is part of the input, so
        # this is a physical prior, not hindsight -- and without it the network
        # drifts static props around the scene (measured on furniture scenes).
        static_mask = (static[..., schema.S_TYPE][..., 1] > 0.5).unsqueeze(-1)
        p_next = torch.where(static_mask, pos, p_next)
        q_next = torch.where(static_mask, quat, q_next)
        v_next = torch.where(static_mask, torch.zeros_like(v_next), v_next)
        w_next = torch.where(static_mask, torch.zeros_like(w_next), w_next)
        out.update({"pos": p_next, "quat": q_next, "linvel": v_next, "angvel": w_next})
        return out

    def forward_window(self, batch, rollout_len: int = 0):
        """Teacher forced predictions for every transition inside the window."""
        pos, quat = batch["pos"], batch["quat"]
        b, t, n = pos.shape[:3]
        flat = lambda x: x.reshape(b * t, *x.shape[2:])
        out = self(
            static=batch["static"][:, None].expand(b, t, n, schema.STATIC_DIM).reshape(b * t, n, schema.STATIC_DIM),
            pos=flat(pos), quat=flat(quat), lin=flat(batch["linvel"]), ang=flat(batch["angvel"]),
            action=flat(batch["action"]), glob=flat(batch["glob"]),
            entity_mask=batch["entity_mask"][:, None].expand(b, t, n).reshape(b * t, n),
        )
        return {k: v.reshape(b, t, *v.shape[1:]) for k, v in out.items()}

    def rollout(self, batch, horizon: int, teacher_prob: float = 0.0, generator=None,
                noise_std: float = 0.0, clip_floor: bool = False):
        """Free-running rollout, differentiable: stage 2 trains *through* it.

        Callers that only evaluate must wrap this in torch.no_grad().
        """
        pos, quat = batch["pos"][:, 0], batch["quat"][:, 0]
        lin, ang = batch["linvel"][:, 0], batch["angvel"][:, 0]
        outs = []
        for k in range(horizon):
            o = self(
                static=batch["static"], pos=pos, quat=quat, lin=lin, ang=ang,
                action=batch["action"][:, k], glob=batch["glob"][:, k],
                entity_mask=batch["entity_mask"],
            )
            outs.append({key: o[key] for key in
                         ("pos", "quat", "linvel", "angvel", "dv", "contact_logit") if key in o})
            pos, quat = o["pos"], o["quat"]
            lin, ang = o["linvel"], o["angvel"]
            if clip_floor:
                # inference-time physical projection: nothing sinks through the floor
                half = batch["static"][..., schema.S_HALF] * schema.HALF_SCALE   # [B,N,3]
                min_z = half[..., 2] * 0.9                                       # [B,N]
                below = pos[..., 2] < min_z
                z = torch.maximum(pos[..., 2], min_z)
                pos = torch.stack([pos[..., 0], pos[..., 1], z], dim=-1)
                vz = torch.where(below, torch.clamp(lin[..., 2], min=0.0), lin[..., 2])
                lin = torch.stack([lin[..., 0], lin[..., 1], vz], dim=-1)
            if noise_std > 0:
                # make the model tolerant of its own drift instead of needing ground truth
                pos = pos + torch.randn_like(pos) * (0.004 * noise_std)
                lin = lin + torch.randn_like(lin) * (0.03 * noise_std)
                ang = ang + torch.randn_like(ang) * (0.03 * noise_std)
                quat = ig.quat_normalize(quat + torch.randn_like(quat) * (0.002 * noise_std))
            if teacher_prob > 0 and k + 1 < horizon:
                take = torch.rand(pos.shape[0], 1, 1, generator=generator,
                                  device=pos.device) < teacher_prob
                pos = torch.where(take, batch["pos"][:, k + 1], pos)
                quat = torch.where(take, batch["quat"][:, k + 1], quat)
                lin = torch.where(take, batch["linvel"][:, k + 1], lin)
                ang = torch.where(take, batch["angvel"][:, k + 1], ang)
        return {key: torch.stack([o[key] for o in outs], dim=1) for key in outs[0]}

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
