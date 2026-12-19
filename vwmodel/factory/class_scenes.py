"""Class-conditioned MuJoCo scenes sampled from configs/physics_priors.json.

This is the *first* class->data bridge: object class + counter-surface choose
the ranges for shape, half extents, mass, pair friction and restitution.  The
resulting tensors still fit schema 1.1 exactly; the class/material labels live
in per-episode meta_json (sidecar) until we decide to add a class slot.

Two scene modes:
  drop  : object released above a surface (bounce / impact prior)
  slide : object placed on a surface and pushed horizontally (friction / tip)

Only one moving object per scene for this pilot; multi-object class scenes are
a later step.  Glass is an unbreakable rigid proxy at low energy -- see
runs/PHYSICS_PRIORS_2026-12-20.md §4.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from vwmodel.factory.spec import ActionSpec, EntitySpec, SceneSpec, quat_axis_angle

PRIORS_PATH = Path(__file__).resolve().parents[2] / "configs" / "physics_priors.json"
_priors = None

# Low-energy drop ranges (metres above the supporting top).  Ball ranges include
# the official drop-test height; cup/book/brick ranges stay deliberately low
# because the rigid proxy cannot break (glass) or bounce realistically (paper).
DROP_HEIGHT = {
    "basketball": (0.8, 1.8),
    "soccer_ball": (0.8, 2.0),
    "glass_cup_small": (0.03, 0.12),
    "glass_cup_medium": (0.04, 0.18),
    "glass_cup_large": (0.04, 0.20),
    "book": (0.05, 0.35),
    "brick": (0.03, 0.15),
    "plastic_cup": (0.05, 0.30),
}

# Horizontal acceleration (m/s^2) for the slide mode; mass does not matter for
# the acceleration we ask for, only the force = mass * accel.
SLIDE_ACCEL = {
    "basketball": (4.0, 18.0),
    "soccer_ball": (4.0, 18.0),
    "glass_cup_small": (3.0, 12.0),
    "glass_cup_medium": (3.0, 12.0),
    "glass_cup_large": (3.0, 12.0),
    "book": (2.0, 10.0),
    "brick": (4.0, 16.0),
    "plastic_cup": (3.0, 12.0),
}


def load_priors():
    global _priors
    if _priors is None:
        _priors = json.loads(PRIORS_PATH.read_text(encoding="utf-8"))
    return _priors


def _u(rng, block):
    lo, hi = block["range"]
    return float(rng.uniform(lo, hi))


def _box_half(o, rng):
    h = o["geometry"]["half_m"]
    return (float(rng.uniform(*h["x"]["range"])),
            float(rng.uniform(*h["y"]["range"])),
            float(rng.uniform(*h["z"]["range"])))


def _obj_shape(o, rng):
    shape = o["shape"]
    if shape == "sphere":
        r = _u(rng, o["geometry"]["radius_m"])
        return shape, (r, r, r)
    if shape == "cylinder":
        r = _u(rng, o["geometry"]["radius_m"])
        z = _u(rng, o["geometry"]["height_m"]) / 2.0
        return shape, (r, r, z)
    if shape == "box":
        return shape, _box_half(o, rng)
    raise ValueError("unsupported class shape %r" % shape)


def _surface(surface_name, rng, priors):
    s = priors["surfaces"][surface_name]
    ground = EntitySpec(eid=0, name="ground", shape="box",
                        half=(15.0, 15.0, 0.05), mass=0.0,
                        friction=0.0, restitution=0.0, lin_damp=0.0, ang_damp=0.0,
                        etype="static", pos=(0.0, 0.0, -0.05), role="ground")
    if s["kind"] == "floor":
        half = tuple(float(v) for v in s["geometry"]["half_m"])
        top = float(s["placement"]["top_height_m"])
        ground.half = half
        ground.pos = (0.0, 0.0, top - half[2])
        return [ground], top, 1
    g = s["geometry"]
    hx = _u(rng, g["half_x_m"]); hy = _u(rng, g["half_y_m"])
    hz = _u(rng, g["half_z_m"])
    top = _u(rng, s["placement"]["top_height_m"])
    table = EntitySpec(eid=1, name="table", shape="box", half=(hx, hy, hz), mass=0.0,
                       friction=0.0, restitution=0.0, lin_damp=0.0, ang_damp=0.0,
                       etype="static", pos=(0.0, 0.0, top - hz), role="body")
    # keep a ground below the table so a pushed object can fall off realistically
    # (and QA's ground-penetration check is meaningful).
    return [ground, table], top, 2


def build_class_scene(class_name: str, surface_name: str, mode: str, seed: int,
                      priors=None, family: str | None = None):
    """Sample one class-conditioned SceneSpec.  Returns (spec, info) or None."""
    priors = priors or load_priors()
    if class_name not in priors["objects"]:
        raise KeyError(class_name)
    if surface_name not in priors["surfaces"]:
        raise KeyError(surface_name)
    if mode not in ("drop", "slide"):
        raise ValueError(mode)
    o = priors["objects"][class_name]
    s = priors["surfaces"][surface_name]
    rng = np.random.default_rng(int(seed) + 1009)

    surface_entities, top, obj_eid = _surface(surface_name, rng, priors)
    shape, half = _obj_shape(o, rng)
    mass = _u(rng, o["mass"])
    smat = s["material"]
    mu = float(rng.uniform(*priors["pair_friction"]["rows"][o["contact_material"]]["ranges"][smat]))
    rest = float(rng.uniform(*o["restitution"]["by_surface"][smat]))

    # Keep the object over the support: floor allows a wide spread, table a
    # small area near its centre.  For slide, centre it so it cannot start off
    # the support and the horizontal push has room.
    if s["kind"] == "floor":
        x, y = (float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-1.5, 1.5)))
        if mode == "slide":
            x = float(rng.uniform(-0.4, 0.4)); y = float(rng.uniform(-0.4, 0.4))
    else:
        x = float(rng.uniform(-0.15, 0.15) * s["geometry"]["half_x_m"]["range"][0])
        y = float(rng.uniform(-0.15, 0.15) * s["geometry"]["half_y_m"]["range"][0])

    quat = quat_axis_angle((0.0, 0.0, 1.0), float(rng.uniform(0.0, 2.0 * np.pi)))
    drop = 0.0
    actions = []
    if mode == "drop":
        drop = float(rng.uniform(*DROP_HEIGHT[class_name]))
        z = top + half[2] + drop + 0.003
    else:
        z = top + half[2] + 0.003
        ang = float(rng.uniform(0.0, 2.0 * np.pi))
        acc = float(rng.uniform(*SLIDE_ACCEL[class_name]))
        start = int(rng.integers(4, 15))
        end = int(rng.integers(start + 8, min(40, start + 26)))
        actions.append(ActionSpec(eid=obj_eid, direction=(float(np.cos(ang)), float(np.sin(ang)), 0.0),
                                  magnitude=float(mass * acc), start_frame=start, end_frame=end))

    obj = EntitySpec(eid=obj_eid, name="obj", shape=shape, half=half, mass=float(mass),
                     friction=float(np.clip(mu, 0.0, 1.0)),
                     restitution=float(np.clip(rest, 0.0, 0.95)),
                     lin_damp=0.0, ang_damp=0.0, etype="dynamic",
                     pos=(x, y, float(z)), quat=quat, role="body")
    fam = family or ("class_" + class_name)
    sp = SceneSpec(seed=int(seed), family=fam, fps=60, n_frames=128,
                   gravity=(0.0, 0.0, -9.81), use_gravity=True,
                   entities=surface_entities + [obj], actions=actions,
                   substeps=8, iterations=20, action_mode="force",
                   variant=("class_%s_%s" % (class_name, mode)))
    info = {
        "class_name": class_name, "surface_name": surface_name,
        "surface_material": smat, "mode": mode, "drop_height": drop,
        "prior_version": priors.get("meta", {}).get("version"),
        "class_scene": True, "breakable": False,
    }
    return sp, info


def default_schedule():
    """Object -> allowed surfaces, both modes.  A small, balanced class pilot."""
    floor = ["floor_wood", "floor_tile", "floor_concrete", "floor_carpet", "floor_grass"]
    table = ["table_wood", "table_glass", "table_metal", "table_plastic"]
    return {
        "basketball": floor,
        "soccer_ball": floor,
        "glass_cup_small": table,
        "glass_cup_medium": table,
        "glass_cup_large": table,
        "book": table,
        "plastic_cup": table,
        "brick": ["floor_tile", "floor_concrete", "floor_wood"],
    }
