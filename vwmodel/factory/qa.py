"""Data quality gate: nothing enters a shard without passing this."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from vwmodel import geom, schema
from vwmodel.factory.contact_label import contact_matrix
from vwmodel.factory.backends.base import Trajectory


@dataclass
class QAResult:
    ok: bool
    reasons: list[str] = field(default_factory=list)
    stats: dict = field(default_factory=dict)


LIMITS = {
    "max_speed": 60.0,
    "max_penetration": 0.15,
    "min_alive_speed": 0.30,
    "min_alive_disp": 0.02,
    "min_mask_frac": 0.95,
}


def check(traj: Trajectory, limits: dict | None = None) -> QAResult:
    lim = {**LIMITS, **(limits or {})}
    reasons: list[str] = []
    half = traj.static[:, schema.S_HALF].astype(np.float64) * schema.HALF_SCALE
    is_dynamic = traj.static[:, schema.S_TYPE.start + 0] > 0.5

    speed = np.linalg.norm(traj.linvel, axis=-1)
    vmax = float(speed.max())
    if vmax > lim["max_speed"]:
        reasons.append(f"speed_explosion({vmax:.1f})")

    # world-space AABB half height, so rotated bodies are handled correctly
    rot = geom.quat_to_matrix(traj.quat)                      # [T,N,3,3]
    hz = np.einsum("tni,ni->tn", np.abs(rot[..., 2, :]), half)  # [T,N]
    bottom = traj.pos[..., 2] - hz
    pen = float(-bottom[:, is_dynamic].min()) if is_dynamic.any() else 0.0
    if pen > lim["max_penetration"]:
        reasons.append(f"ground_penetration({pen:.3f})")

    mask_frac = float(traj.mask.mean())
    if mask_frac < lim["min_mask_frac"]:
        reasons.append(f"out_of_bounds({1 - mask_frac:.2%})")

    init_overlap = 0.0
    if traj.pos.shape[1] > 1:
        half0 = half.astype(np.float64)
        cm = contact_matrix(traj.pos[0].astype(np.float64), traj.quat[0].astype(np.float64),
                            half0, tol=-0.02)
        np.fill_diagonal(cm, False)
        init_overlap = float(cm.sum())

    disp = float(np.abs(traj.pos[-1] - traj.pos[0]).max())
    if vmax < lim["min_alive_speed"] and disp < lim["min_alive_disp"]:
        reasons.append(f"dead_scene(vmax={vmax:.2f}, disp={disp:.3f})")

    if init_overlap > 0:
        reasons.append(f"initial_overlap({init_overlap:.0f})")

    stats = {
        "vmax": vmax,
        "init_overlap": init_overlap,
        "vmean": float(speed.mean()),
        "displacement": disp,
        "penetration": pen,
        "mask_frac": mask_frac,
        "n_ent": int(traj.static.shape[0]),
        "T": int(traj.pos.shape[0]),
    }
    return QAResult(ok=not reasons, reasons=reasons, stats=stats)
