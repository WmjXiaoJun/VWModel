"""MuJoCo 4.x backend: the primary ground-truth source.

Why not Blender (design doc 5.3): Blender's rigid body API exposes no
velocities, no contact manifold and no way to apply a force to a single body.
MuJoCo gives all three, so counterfactual "same force, different mass" samples
become physically meaningful instead of kinematic approximations.

Engine notes (calibrated on this machine, see _scratch/calib*.py):
* friction combination is max(f1, f2)  -> static geoms use friction 0.
* MuJoCo contacts are nearly perfectly inelastic at our timestep, so
  restitution is realised explicitly as a post-step normal impulse
  (J = (1+e) * m * v_n), which keeps e a real, monotone knob.
* mass is written as geom density = mass / volume so inertia stays exact.
"""
from __future__ import annotations

import math

import numpy as np

from vwmodel import schema
from vwmodel.factory.backends.base import Backend, Trajectory
from vwmodel.factory.spec import SceneSpec

SUBSTEPS = 8
CONTACT_TOL = 0.02


def _volume(shape: str, half) -> float:
    hx, hy, hz = half
    if shape == "box":
        return 8.0 * hx * hy * hz
    if shape == "sphere":
        return 4.0 / 3.0 * math.pi * hx * hy * hz
    if shape == "capsule":
        # cylinder body + two hemispherical caps
        return math.pi * hx * hy * (2.0 * hz) + 4.0 / 3.0 * math.pi * hx * hy * hx
    return math.pi * hx * hy * (2.0 * hz)


def _fmt(v) -> str:
    return " ".join(f"{float(x):.6g}" for x in v)


def _geom_of(shape: str, half) -> tuple[str, str]:
    """MuJoCo (geom type, size string) for one primitive."""
    if shape == "box":
        return "box", _fmt(half)
    if shape == "sphere":
        return "sphere", f"{half[0]:.6g}"
    if shape == "capsule":
        return "capsule", f"{half[0]:.6g} {half[2]:.6g}"
    if shape == "cylinder":
        return "cylinder", f"{half[0]:.6g} {half[2]:.6g}"
    raise ValueError(f"unknown shape {shape!r}")


def build_xml(spec: SceneSpec) -> str:
    dt = 1.0 / (spec.fps * SUBSTEPS)
    g = spec.gravity if spec.use_gravity else (0.0, 0.0, 0.0)
    lines = [
        '<mujoco model="vwmodel">',
        f'  <option timestep="{dt:.8g}" gravity="{_fmt(g)}" integrator="implicitfast"'
        ' cone="elliptic" impratio="10" iterations="20" tolerance="1e-8"/>',
        '  <default><geom solimp="0.95 0.99 0.001" condim="3" solref="0.004 1"/></default>',
        "  <worldbody>",
    ]
    for e in spec.entities:
        if e.shape == "box":
            geom_type, size = "box", _fmt(e.half)
        elif e.shape == "sphere":
            geom_type, size = "sphere", f"{e.half[0]:.6g}"
        elif e.shape == "capsule":
            geom_type, size = "capsule", f"{e.half[0]:.6g} {e.half[2]:.6g}"
        else:
            geom_type, size = "cylinder", f"{e.half[0]:.6g} {e.half[2]:.6g}"
        parts = list(getattr(e, "parts", None) or [])
        vol = _volume(e.shape, e.half) + sum(_volume(s, h) for s, h, _ in parts)
        dens = e.mass / max(vol, 1e-9)
        lines.append(f'    <body name="{e.name}" pos="{_fmt(e.pos)}" quat="{_fmt(e.quat)}">')
        if e.etype != "static":
            lines.append("      <freejoint/>")
        lines.append(
            f'      <geom type="{geom_type}" size="{size}" density="{dens:.6g}"'
            f' friction="{e.friction:.6g} 0.005 0.0001" rgba="0.7 0.7 0.75 1"/>'
        )
        for p_shape, p_half, p_off in parts:
            p_geom, p_size = _geom_of(p_shape, p_half)
            lines.append(
                f'      <geom type="{p_geom}" size="{p_size}" pos="{_fmt(p_off)}"'
                f' density="{dens:.6g}" friction="{e.friction:.6g} 0.005 0.0001"'
                f' rgba="0.7 0.7 0.75 1"/>'
            )
        lines.append("    </body>")
    lines.append("  </worldbody>")
    lines.append("</mujoco>")
    return "\n".join(lines)


def _restitution_pass(model, data, spec, body_ids, body_to_idx, is_static, dof_adr, v_before):
    """Give a contact its outgoing normal speed ~ e * incoming normal speed.

    MuJoCo's soft contacts are effectively inelastic at 1/480 s, so the bounce
    is inserted explicitly.  Doing it inside the substep loop (instead of once
    per frame) keeps the body from being re-damped by the contact solver on the
    following substep.
    """
    for c in data.contact[: data.ncon]:
        j1 = body_to_idx.get(int(model.geom_bodyid[c.geom1]))
        j2 = body_to_idx.get(int(model.geom_bodyid[c.geom2]))
        if j1 is None or j2 is None or j1 == j2:
            continue
        for i, j in ((j1, j2), (j2, j1)):
            if is_static[i] or not is_static[j]:
                continue
            eid = spec.entities[i].eid
            e = spec.entities[i].restitution
            if e < 0.02 or eid not in v_before:
                continue
            bid = body_ids[eid]
            out = np.asarray(data.xpos[bid], np.float64) - np.asarray(c.pos, np.float64)
            nrm = float(np.linalg.norm(out))
            if nrm < 1e-9:
                continue
            out = out / nrm
            vn_in = -float(np.dot(v_before[eid], out))      # closing speed > 0
            if vn_in < 0.2:
                continue
            a = dof_adr[eid]
            v = np.asarray(data.qvel[a:a + 3], np.float64).copy()
            vn_now = float(np.dot(v, out))
            if vn_now > 0.5 * vn_in:                       # already separating
                continue
            v = v - vn_now * out + e * vn_in * out
            data.qvel[a:a + 3] = np.clip(v, -30.0, 30.0)


class MujocoBackend(Backend):
    name = "mujoco"

    def rollout(self, specs: list[SceneSpec]) -> list[Trajectory]:
        return [self._run(s) for s in specs]

    def _run(self, spec: SceneSpec) -> Trajectory:
        import mujoco

        model = mujoco.MjModel.from_xml_string(build_xml(spec))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        index = {e.eid: i for i, e in enumerate(spec.entities)}
        body_ids = {}
        for e in spec.entities:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, e.name)
            if bid < 0:
                raise RuntimeError(f"body not found {e.name}")
            body_ids[e.eid] = bid
        eid_to_idx = {body_ids[eid]: i for eid, i in index.items()}
        dof_adr = {eid: int(model.jnt_dofadr[model.body_jntadr[bid]])
                   for eid, bid in body_ids.items()
                   if spec.entities[index[eid]].etype != "static"}
        is_static = np.array([e.etype == "static" for e in spec.entities])

        n = len(spec.entities)
        t_len = spec.n_frames
        pos = np.zeros((t_len, n, 3), np.float32)
        quat = np.zeros((t_len, n, 4), np.float32)
        lin = np.zeros((t_len, n, 3), np.float32)
        ang = np.zeros((t_len, n, 3), np.float32)
        action = np.zeros((t_len, n, schema.ACTION_DIM), np.float32)
        contact = np.zeros((t_len, n, n), bool)
        res = np.zeros(6, np.float64)

        restitution_any = any((not is_static[i]) and spec.entities[i].restitution >= 0.02
                              for i in range(n))
        acts = {a.eid: a for a in spec.actions}
        for t in range(t_len):
            data.xfrc_applied[:] = 0.0
            for eid, a in acts.items():
                if a.start_frame <= t < a.end_frame:
                    d = np.asarray(a.direction, np.float64)
                    d = d / max(np.linalg.norm(d), 1e-9)
                    f = d * a.magnitude
                    data.xfrc_applied[body_ids[eid], 0:3] = f
                    action[t, index[eid], 0:3] = f.astype(np.float32)

            for _ in range(SUBSTEPS):
                v_before = None
                if restitution_any:
                    v_before = {eid: np.asarray(data.qvel[a:a + 3], np.float64).copy()
                                for eid, a in dof_adr.items()}
                mujoco.mj_step(model, data)
                if v_before is not None:
                    _restitution_pass(model, data, spec, body_ids, eid_to_idx, is_static,
                                      dof_adr, v_before)


            for e in spec.entities:
                bid = body_ids[e.eid]
                i = index[e.eid]
                pos[t, i] = data.xpos[bid]
                quat[t, i] = data.xquat[bid]
                mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, bid, res, 0)
                ang[t, i] = res[0:3]
                lin[t, i] = res[3:6]

            hit = np.zeros((n, n), bool)
            for c in data.contact[: data.ncon]:
                i1 = eid_to_idx.get(model.geom_bodyid[c.geom1])
                i2 = eid_to_idx.get(model.geom_bodyid[c.geom2])
                if i1 is None or i2 is None or i1 == i2:
                    continue
                if c.dist < CONTACT_TOL:
                    hit[i1, i2] = hit[i2, i1] = True

            contact[t] = hit

        static = np.stack([
            schema.build_static(
                mass=e.mass, friction=e.friction, restitution=e.restitution,
                lin_damp=e.lin_damp, ang_damp=e.ang_damp, etype=e.etype,
                half=tuple(e.half), shape=e.shape,
            ) for e in spec.entities
        ]).astype(np.float32)
        dt = 1.0 / spec.fps
        glob = np.stack([
            schema.build_glob(np.asarray(spec.gravity), dt, spec.use_gravity,
                              (t + 1) / t_len, n / schema.MAX_ENTITIES)
            for t in range(t_len)
        ]).astype(np.float32)
        mask = (
            (np.abs(pos[:, :, 0]) < 14.5)
            & (np.abs(pos[:, :, 1]) < 14.5)
            & (pos[:, :, 2] > -1.0)
        )
        meta = {
            "family": spec.family, "seed": int(spec.seed), "n_ent": int(n),
            "action_mode": "force", "backend": "mujoco", "fps": spec.fps,
            "substeps": SUBSTEPS, "iterations": 20, "contact_tol": CONTACT_TOL,
            "pair_id": spec.pair_id, "variant": spec.variant,
            "schema_version": schema.SCHEMA_VERSION,
        }
        return Trajectory(static=static, pos=pos, quat=quat, linvel=lin, angvel=ang,
                          action=action, glob=glob, mask=mask, meta=meta).validate()
