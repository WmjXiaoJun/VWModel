"""P1 domain-randomised variants of existing MuJoCo scenes.

The v11 families are left untouched.  This module wraps a ``SceneSpec`` after
``scenes.make_scene`` and changes one *axis* only, so new data can be generated
in ``data/raw_v12`` without invalidating v11:

  gravity_tilt15  : |g| fixed, tilted 10-20 degrees in a random azimuth
  gravity_half    : 0.5 x gravity
  gravity_double  : 2 x gravity
  gravity_zero    : zero gravity (use action-bearing families)
  material_low_friction / material_high_friction
  material_low_restitution / material_high_restitution / material_wide_mass
  action_3d       : rotate each existing force direction to a random unit vector
  action_multi    : add a second concurrent force on another dynamic body
  action_scale    : multiply existing force magnitudes by 0.5-2.5
  support_extra   : no physical change; the generator samples the support-heavy
                    families (table/ledge/shelf/stairs/furniture) for coverage
  density_stress  : no physical change; sample the 20-28-body stress family

All transforms are deterministic in (base_seed, axis) and are recorded in the
scene's ``variant`` member (which lands in the raw meta_json).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from vwmodel import schema
from vwmodel.factory.spec import ActionSpec

ACTION_FAMILIES = (
    "collision", "stack", "scatter", "domino", "table", "billiards",
    "bowling", "gap", "furniture", "stairs", "shelf", "ledge",
)
SUPPORT_FAMILIES = ("table", "ledge", "shelf", "stairs", "furniture")


def _unit(rng, up=False):
    v = rng.normal(size=3)
    v = v / max(float(np.linalg.norm(v)), 1e-9)
    if up and v[2] < 0:
        v = -v
    return v


def _dyn(spec):
    return [e for e in spec.entities if e.etype == "dynamic"]


def apply_variation(spec, axis: str, rng=None):
    """Return a deep-copied, single-axis variant of ``spec`` (or None if N/A)."""
    if rng is None:
        rng = np.random.default_rng(spec.seed + 7919)
    sp = copy.deepcopy(spec)
    sp.variant = axis
    dyn = _dyn(sp)

    if axis == "gravity_tilt15":
        a = math.radians(float(rng.uniform(10.0, 20.0)))
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        g = 9.81
        sp.gravity = (g * math.sin(a) * math.cos(phi),
                      g * math.sin(a) * math.sin(phi),
                      -g * math.cos(a))
        sp.use_gravity = True
    elif axis == "gravity_half":
        sp.gravity = tuple(float(x) * 0.5 for x in sp.gravity)
        sp.use_gravity = True
    elif axis == "gravity_double":
        sp.gravity = tuple(float(x) * 2.0 for x in sp.gravity)
        sp.use_gravity = True
    elif axis == "gravity_zero":
        sp.gravity = (0.0, 0.0, 0.0)
        sp.use_gravity = False
        if not sp.actions:
            return None
    elif axis == "material_low_friction":
        for e in dyn:
            e.friction = float(rng.uniform(0.02, 0.10))
    elif axis == "material_high_friction":
        for e in dyn:
            e.friction = float(rng.uniform(0.80, 1.0))
    elif axis == "material_low_restitution":
        for e in dyn:
            e.restitution = float(rng.uniform(0.0, 0.05))
    elif axis == "material_high_restitution":
        for e in dyn:
            e.restitution = float(rng.uniform(0.85, 0.95))
    elif axis == "material_wide_mass":
        for e in dyn:
            e.mass = float(np.clip(10.0 ** rng.uniform(-1.0, 1.1),
                                   schema.MASS_MIN, schema.MASS_MAX))
    elif axis == "action_3d":
        if not sp.actions:
            return None
        for a in sp.actions:
            a.direction = tuple(float(x) for x in _unit(rng))
    elif axis == "action_multi":
        if not sp.actions or len(dyn) < 2:
            return None
        a0 = sp.actions[0]
        eid0 = a0.eid
        others = [e.eid for e in dyn if e.eid != eid0]
        if not others:
            return None
        eid2 = int(rng.choice(others))
        a0.end_frame = min(int(a0.end_frame), sp.n_frames)
        start = min(int(a0.start_frame) + int(rng.integers(0, 15)), max(0, sp.n_frames - 6))
        end = min(sp.n_frames, max(int(a0.end_frame) + int(rng.integers(0, 15)),
                                  start + 6))
        sp.actions.append(ActionSpec(
            eid=eid2,
            direction=tuple(float(x) for x in _unit(rng)),
            magnitude=float(a0.magnitude * rng.uniform(0.4, 0.8)),
            start_frame=start, end_frame=end))
    elif axis == "action_scale":
        if not sp.actions:
            return None
        k = float(rng.uniform(0.5, 2.5))
        for a in sp.actions:
            a.magnitude = float(a.magnitude * k)
    elif axis in ("support_extra", "density_stress"):
        pass
    else:
        raise ValueError("unknown variation axis: %r" % (axis,))
    return sp
