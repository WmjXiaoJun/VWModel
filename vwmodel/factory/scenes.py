"""Procedural scene families (design doc section 5.1).

Actions are external forces in Newtons applied to one entity, so the same force
on a heavier body produces less acceleration - which is exactly the physical
rule the counterfactual stage has to learn.
"""
from __future__ import annotations

import math

import numpy as np

from vwmodel import schema
from vwmodel.factory.spec import ActionSpec, EntitySpec, SceneSpec, quat_axis_angle, rot_y

FPS = 60
N_FRAMES = 128
GROUND_HALF = (15.0, 15.0, 0.05)
GROUND_FRICTION = 0.0   # MuJoCo combines friction as max(); 0 lets the body value dominate
GROUND_RESTITUTION = 0.0


def _rng(seed: int) -> np.random.Generator:
    return np.random.default_rng(seed)



def _shape_choice(rng):
    """Random body shape from whatever the active schema supports."""
    pool = ["box", "sphere", "cylinder"]
    if "capsule" in schema.SHAPES:
        pool.append("capsule")
    return str(rng.choice(pool))

def _ground() -> EntitySpec:
    return EntitySpec(
        eid=0, name="ground", shape="box", half=GROUND_HALF, mass=0.0,
        friction=GROUND_FRICTION, restitution=GROUND_RESTITUTION,
        lin_damp=0.0, ang_damp=0.0, etype="static",
        pos=(0.0, 0.0, -GROUND_HALF[2]), role="ground",
    )


def _body(rng, eid, pos, half=None, shape=None, mass=None, friction=None,
          restitution=None, quat=(1.0, 0.0, 0.0, 0.0), damp=(0.0, 0.0)) -> EntitySpec:
    if shape is None:
        # cylinder was implemented everywhere but never sampled; give it a
        # real share so the model sees rolling/edge contacts too
        pool = ["box", "box", "sphere", "cylinder"]
        if "capsule" in schema.SHAPES:
            pool += ["capsule", "capsule"]
        shape = str(rng.choice(pool))
    if half is None:
        h = float(rng.uniform(0.12, 0.35))
        if shape == "box":
            half = tuple(float(x) for x in rng.uniform(0.12, 0.35, 3))
        elif shape in ("cylinder", "capsule"):
            r = float(rng.uniform(0.08, 0.2))
            half = (r, r, float(rng.uniform(0.1, 0.3)))
        else:
            half = (h, h, h)
    return EntitySpec(
        eid=eid, name=f"body{eid}", shape=shape, half=tuple(float(x) for x in half),
        mass=float(mass if mass is not None else 10 ** rng.uniform(-0.6, 0.7)),
        friction=float(friction if friction is not None else rng.uniform(*schema.FRICTION_RANGE)),
        restitution=float(restitution if restitution is not None else rng.uniform(0.0, 0.6)),
        lin_damp=float(damp[0]), ang_damp=float(damp[1]),
        etype="dynamic", pos=tuple(float(x) for x in pos), quat=quat, role="body",
    )


def _push(ents, eid: int, direction, accel: float, start: int, dur: int) -> ActionSpec:
    mass = next(e.mass for e in ents if e.eid == eid)
    return ActionSpec(
        eid=eid, direction=tuple(float(x) for x in direction),
        magnitude=float(mass * accel), start_frame=int(start), end_frame=int(start + dur),
    )


def _finish(family, seed, ents, acts, gravity=(0.0, 0.0, -9.81), use_gravity=True,
            pair_id="", variant="ref") -> SceneSpec:
    return SceneSpec(
        seed=seed, family=family, fps=FPS, n_frames=N_FRAMES,
        gravity=tuple(gravity), use_gravity=use_gravity,
        entities=ents, actions=acts, action_mode="force",
        pair_id=pair_id, variant=variant,
    )


# ------------------------------------------------------------------ families --
def family_freefall(seed: int) -> SceneSpec:
    rng = _rng(seed)
    ents = [_ground()]
    placed: list[tuple[np.ndarray, float]] = []
    n = int(rng.integers(2, 7))
    for i in range(n):
        for _attempt in range(40):
            pos = np.array([rng.uniform(-1.8, 1.8), rng.uniform(-1.8, 1.8),
                            rng.uniform(0.8, 2.2)])
            r = float(rng.uniform(0.12, 0.35)) * 1.75       # conservative bounding radius
            if all(np.linalg.norm(pos - p) > (r + pr + 0.06) for p, pr in placed):
                break
        else:
            continue
        placed.append((pos, r))
        q = quat_axis_angle(rng.normal(size=3), rng.uniform(0.0, math.pi))
        ents.append(_body(rng, len(ents), tuple(float(x) for x in pos), quat=q))
    return _finish("freefall", seed, ents, [])


def family_collision(seed: int) -> SceneSpec:
    rng = _rng(seed)
    ents = [_ground()]
    n = int(rng.integers(2, 5))
    cursor = float(rng.uniform(0.3, 0.6))
    for i in range(n):
        h = float(rng.uniform(0.12, 0.3))
        cursor += h + 0.10
        ents.append(_body(rng, i + 1, (cursor, rng.uniform(-0.4, 0.4), h),
                          half=(h, h, h), shape=_shape_choice(rng),
                          mass=float(10 ** rng.uniform(-0.6, 0.9)),
                          restitution=float(rng.uniform(0.0, 0.6))))
        cursor += h + 0.02
    accel = float(rng.uniform(4.0, 15.0))
    acts = [_push(ents, 1, (1, 0, 0), accel, 10, int(rng.integers(15, 40)))]
    return _finish("collision", seed, ents, acts)


def family_stack(seed: int) -> SceneSpec:
    rng = _rng(seed)
    ents = [_ground()]
    h = 0.2
    height = float(rng.uniform(1.6, 3.2))
    layers = max(1, int(height / (2 * h)))
    cx, cy = float(rng.uniform(-0.3, 0.3)), float(rng.uniform(-0.3, 0.3))
    eid = 1
    bottom = []
    for layer in range(layers):
        base_z = h + 2 * h * layer + 0.003 * layer
        per_layer = 3 if layer < 2 else 2 if layer < 4 else 1
        for k in range(per_layer):
            x = cx + (k - (per_layer - 1) / 2) * (2 * h + 0.006)
            ents.append(_body(rng, eid, (x, cy + float(rng.normal(0, 0.002)), base_z),
                             half=(h, h, h), shape="box",
                             mass=float(10 ** rng.uniform(-0.4, 0.4)),
                             friction=float(rng.uniform(0.4, 0.9)),
                             restitution=0.0))
            if layer == 0:
                bottom.append(eid)
            eid += 1
            if eid > 16:
                break
        if eid > 16:
            break
    # push a mid-height block sideways so the tower topples instead of being pinned
    accel = float(rng.uniform(6.0, 25.0))
    side = bottom[0] if rng.random() < 0.5 else (eid - 1)
    acts = [_push(ents, side, (1, 0, 0), accel, 10, int(rng.integers(8, 20)))]
    return _finish("stack", seed, ents, acts)


def family_scatter(seed: int) -> SceneSpec:
    rng = _rng(seed)
    ents = [_ground()]
    n = int(rng.integers(8, 15))
    h = 0.15
    y = float(rng.uniform(-0.2, 0.2))
    for i in range(n):
        x = 0.6 + i * (2 * h + 0.03)
        ents.append(_body(rng, i + 1, (x, y + float(rng.normal(0, 0.003)), h),
                          half=(h, h, h), shape="box",
                          mass=float(rng.uniform(0.3, 2.0)),
                          friction=float(rng.uniform(0.05, 0.3)),
                          restitution=float(rng.uniform(0.0, 0.3))))
    accel = float(rng.uniform(120.0, 300.0))
    acts = [_push(ents, 1, (1, 0, 0), accel, 8, int(rng.integers(8, 14)))]
    return _finish("scatter", seed, ents, acts)


def family_ramp(seed: int) -> SceneSpec:
    rng = _rng(seed)
    ents = [_ground()]
    theta = float(rng.uniform(math.radians(16), math.radians(38)))
    ramp_half = (2.6, 1.6, 0.06)
    ramp_pos = (0.0, 0.0, 0.75)
    ents.append(EntitySpec(
        eid=1, name="ramp", shape="box", half=ramp_half, mass=0.0,
        friction=0.0, restitution=0.0,
        lin_damp=0.0, ang_damp=0.0, etype="static",
        pos=ramp_pos, quat=rot_y(theta), role="body",
    ))
    n = int(rng.integers(1, 4))
    for i in range(n):
        hy = float(rng.uniform(0.12, 0.25))
        u = -1.9 + 1.3 * i
        local = np.array([u, rng.uniform(-0.8, 0.8), ramp_half[2] + hy + 0.004])
        c, s = math.cos(theta), math.sin(theta)
        world = np.array([c * local[0] + s * local[2], local[1],
                          -s * local[0] + c * local[2]]) + np.array(ramp_pos)
        ents.append(_body(rng, i + 2, world, half=(hy, hy, hy), shape="box",
                          mass=float(10 ** rng.uniform(-0.3, 0.6)),
                          friction=float(rng.uniform(0.02, 0.45)),
                          restitution=0.0, quat=rot_y(theta)))
    return _finish("ramp", seed, ents, [])


def _pile(seed: int, lo: int, hi: int) -> SceneSpec:
    rng = _rng(seed)
    ents = [_ground()]
    n = int(rng.integers(lo, hi + 1))
    for i in range(n):
        h = float(rng.uniform(0.10, 0.20))
        x = rng.uniform(-1.2, 1.2)
        y = rng.uniform(-0.5, 0.5)
        z = 0.4 + i * 0.22 + rng.uniform(0.0, 0.1)
        ents.append(_body(rng, i + 1, (x, y, z), half=(h, h, h),
                          shape=_shape_choice(rng),
                          mass=float(10 ** rng.uniform(-0.4, 0.4)),
                          restitution=float(rng.uniform(0.0, 0.3))))
    return _finish("pile", seed, ents, [])


def family_pile(seed: int) -> SceneSpec:
    """Dense 12-20 body pile: teaches the model what many simultaneous contacts look like."""
    return _pile(seed, 12, 20)


def family_stress(seed: int) -> SceneSpec:
    """20-28 bodies; evaluation only for length generalisation."""
    return _pile(seed, 20, 28)


def family_counterfactual(seed: int) -> SceneSpec:
    base_families = ("collision", "scatter", "ramp")
    base = base_families[seed % len(base_families)]
    spec = make_scene(base, seed // 7 + 1)
    rng = _rng(seed + 99)
    cf = str(rng.choice(["mass", "friction", "restitution"]))
    if base in ("collision", "scatter") and rng.random() < 0.25:
        cf = "gravity"
    spec.family = "counterfactual"
    spec.pair_id = f"{base}-{seed // 7 + 1}"
    spec.variant = cf
    if cf == "mass":
        k = 4.0 if rng.random() < 0.5 else 0.25
        for e in spec.entities:
            if e.etype == "dynamic":
                e.mass = float(np.clip(e.mass * k, schema.MASS_MIN, schema.MASS_MAX))
    elif cf == "friction":
        k = 2.0 if rng.random() < 0.5 else 0.0
        for e in spec.entities:
            if e.etype == "dynamic":
                e.friction = float(np.clip(e.friction * k if k else 1.0, 0.0, 1.0))
    elif cf == "restitution":
        e_val = 0.9 if rng.random() < 0.5 else 0.0
        for e in spec.entities:
            if e.etype == "dynamic":
                e.restitution = float(e_val)
    elif cf == "gravity":
        spec.gravity = (0.0, 0.0, -19.62)
        spec.use_gravity = True
    return spec


def family_domino(seed: int) -> SceneSpec:
    """Standing dominoes in a line: rotation-driven chain toppling."""
    rng = _rng(seed)
    ents = [_ground()]
    n = int(rng.integers(8, 14))
    hx, hy, hz = 0.035, 0.11, 0.22
    gap = float(rng.uniform(0.055, 0.10))
    y = float(rng.uniform(-0.15, 0.15))
    x0 = float(rng.uniform(0.4, 0.7))
    for i in range(n):
        ents.append(_body(rng, i + 1, (x0 + i * (2 * hx + gap), y, hz),
                          half=(hx, hy, hz), shape="box",
                          mass=float(rng.uniform(0.15, 0.5)),
                          friction=float(rng.uniform(0.5, 0.9)),
                          restitution=0.0))
    acts = [_push(ents, 1, (1, 0, 0), float(rng.uniform(8.0, 30.0)), 8,
                  int(rng.integers(4, 10)))]
    return _finish("domino", seed, ents, acts)


def family_table(seed: int) -> SceneSpec:
    """Bodies on a raised static platform, one pushed off the edge (support loss)."""
    rng = _rng(seed)
    ents = [_ground()]
    hx = float(rng.uniform(0.9, 1.4))
    hy = float(rng.uniform(0.6, 1.0))
    hz = 0.05
    top = float(rng.uniform(0.45, 0.8))
    ents.append(EntitySpec(
        eid=1, name="table", shape="box", half=(hx, hy, hz), mass=0.0,
        friction=0.0, restitution=0.0, lin_damp=0.0, ang_damp=0.0,
        etype="static", pos=(0.0, 0.0, top - hz), role="table",
    ))
    n = int(rng.integers(2, 5))
    eid = 2
    for i in range(n):
        h = float(rng.uniform(0.08, 0.16))
        ents.append(_body(rng, eid, (float(rng.uniform(-hx * 0.5, hx * 0.2)),
                                     float(rng.uniform(-hy * 0.4, hy * 0.4)),
                                     top + h + 0.002),
                          half=(h, h, h),
                          shape=_shape_choice(rng),
                          mass=float(10 ** rng.uniform(-0.5, 0.4)),
                          friction=float(rng.uniform(0.2, 0.6)),
                          restitution=float(rng.uniform(0.0, 0.4))))
        eid += 1
    acts = [_push(ents, 2, (1, 0, 0), float(rng.uniform(10.0, 35.0)), 10,
                  int(rng.integers(10, 25)))]
    return _finish("table", seed, ents, acts)


def family_billiards(seed: int) -> SceneSpec:
    """Spheres in a walled arena, one struck: elastic bounces off static walls."""
    rng = _rng(seed)
    ents = [_ground()]
    half = float(rng.uniform(1.6, 2.4))
    wall = 0.08
    for name, pos, h in (
        ("wall_x", (half, 0.0, 0.3), (wall, half, 0.3)),
        ("wall_-x", (-half, 0.0, 0.3), (wall, half, 0.3)),
        ("wall_y", (0.0, half, 0.3), (half, wall, 0.3)),
        ("wall_-y", (0.0, -half, 0.3), (half, wall, 0.3)),
    ):
        ents.append(EntitySpec(
            eid=len(ents), name=name, shape="box", half=h, mass=0.0,
            friction=0.0, restitution=float(rng.uniform(0.4, 0.9)),
            lin_damp=0.0, ang_damp=0.0, etype="static", pos=pos, role="wall",
        ))
    n = int(rng.integers(4, 8))
    r = float(rng.uniform(0.10, 0.16))
    placed = []
    for i in range(n):
        for _attempt in range(40):
            p = np.array([rng.uniform(-half * 0.7, half * 0.14),
                          rng.uniform(-half * 0.6, half * 0.6), r])
            if all(np.linalg.norm(p - q) > 2.4 * r for q in placed):
                break
        else:
            continue
        placed.append(p)
        ents.append(_body(rng, len(ents), tuple(float(v) for v in p),
                          half=(r, r, r), shape="sphere",
                          mass=float(rng.uniform(0.15, 0.4)),
                          friction=float(rng.uniform(0.05, 0.2)),
                          restitution=float(rng.uniform(0.6, 0.9))))
    acts = [_push(ents, 5, (1, 0, 0), float(rng.uniform(15.0, 40.0)), 8,
                  int(rng.integers(2, 6)))]
    return _finish("billiards", seed, ents, acts)


def family_bowling(seed: int) -> SceneSpec:
    """A ball rolled into a triangular pin cluster (cylinders): glancing chains."""
    rng = _rng(seed)
    ents = [_ground()]
    r_pin, h_pin = 0.06, 0.20
    n_rows = int(rng.integers(3, 5))
    base_x = float(rng.uniform(1.1, 1.5))
    base_y = float(rng.uniform(-0.1, 0.1))
    gap = 0.16
    eid = 1
    for row in range(n_rows):
        for k in range(row + 1):
            x = base_x + row * gap * 0.86
            y = base_y + (k - row / 2.0) * gap
            ents.append(_body(rng, eid, (x, y, h_pin), half=(r_pin, r_pin, h_pin),
                              shape="cylinder", mass=float(rng.uniform(0.2, 0.4)),
                              friction=float(rng.uniform(0.3, 0.6)), restitution=0.1))
            eid += 1
    r_ball = float(rng.uniform(0.12, 0.16))
    ents.append(_body(rng, eid, (float(rng.uniform(0.2, 0.4)), base_y, r_ball),
                      half=(r_ball, r_ball, r_ball), shape="sphere",
                      mass=float(rng.uniform(0.6, 1.2)),
                      friction=float(rng.uniform(0.1, 0.3)), restitution=0.4))
    acts = [_push(ents, eid, (1, 0, 0), float(rng.uniform(20.0, 45.0)), 8,
                  int(rng.integers(6, 14)))]
    return _finish("bowling", seed, ents, acts)


def family_avalanche(seed: int) -> SceneSpec:
    """Spheres on a ramp above a barricade: many bodies release at once."""
    rng = _rng(seed)
    ents = [_ground()]
    ang = float(rng.uniform(0.25, 0.45))
    ramp_half = (1.6, 1.0, 0.05)
    ents.append(EntitySpec(
        eid=1, name="ramp", shape="box", half=ramp_half, mass=0.0,
        friction=0.0, restitution=0.0, lin_damp=0.0, ang_damp=0.0,
        etype="static", pos=(0.0, 0.0, 0.75),
        quat=quat_axis_angle((0.0, 1.0, 0.0), -ang), role="ramp",
    ))
    ents.append(EntitySpec(
        eid=2, name="wall", shape="box", half=(0.08, 1.0, 0.35), mass=0.0,
        friction=0.0, restitution=0.1, lin_damp=0.0, ang_damp=0.0,
        etype="static", pos=(0.0, 0.0, 0.35), role="wall",
    ))
    n = int(rng.integers(6, 11))
    r = float(rng.uniform(0.07, 0.12))
    eid = 3
    for i in range(n):
        x = float(rng.uniform(-1.3, 0.2))
        y = float(rng.uniform(-0.7, 0.7))
        z = 0.75 + 0.05 + r + (-x) * math.tan(ang)
        ents.append(_body(rng, eid, (x, y, z), half=(r, r, r), shape="sphere",
                          mass=float(rng.uniform(0.1, 0.3)),
                          friction=float(rng.uniform(0.05, 0.2)),
                          restitution=float(rng.uniform(0.1, 0.4))))
        eid += 1
    return _finish("avalanche", seed, ents, [])


def family_gap(seed: int) -> SceneSpec:
    """Two static blocks leaving a narrow slot: the body has to fit through."""
    rng = _rng(seed)
    ents = [_ground()]
    half_w = float(rng.uniform(0.15, 0.30))
    for k, y in enumerate((-1.0, 1.0)):
        ents.append(EntitySpec(
            eid=1 + k, name="gate%d" % k, shape="box",
            half=(0.12, 0.55, half_w), mass=0.0, friction=0.0, restitution=0.1,
            lin_damp=0.0, ang_damp=0.0, etype="static",
            pos=(1.0, y * (0.55 + half_w + 0.02), half_w), role="gate",
        ))
    h = float(rng.uniform(0.09, half_w * 0.85))
    ents.append(_body(rng, 3, (0.2, 0.0, h), half=(h, h, h),
                      shape=_shape_choice(rng),
                      mass=float(rng.uniform(0.3, 0.8)),
                      friction=float(rng.uniform(0.2, 0.5)), restitution=0.2))
    acts = [_push(ents, 3, (1, 0, 0), float(rng.uniform(12.0, 30.0)), 10,
                  int(rng.integers(12, 26)))]
    return _finish("gap", seed, ents, acts)


def family_furniture(seed: int) -> SceneSpec:
    """Static tables built from a top plus four legs, with bodies on top.

    The legs are real collision geometry (so objects can fall between them and
    knock them), but the entity vector keeps one primitive per body: the table
    is one static entity whose shape is the top.
    """
    rng = _rng(seed)
    ents = [_ground()]
    n_tables = int(rng.integers(1, 3))
    for t in range(n_tables):
        top = float(rng.uniform(0.5, 0.9))
        hx = float(rng.uniform(0.45, 0.8))
        hy = float(rng.uniform(0.35, 0.6))
        thick = 0.04
        leg = float(rng.uniform(0.03, 0.05))
        cx = (-1.0 + 1.4 * t) if n_tables > 1 else float(rng.uniform(-0.3, 0.3))
        legs = []
        for sx in (-1, 1):
            for sy in (-1, 1):
                legs.append(("box", (leg, leg, (top - thick) / 2.0),
                             (sx * (hx - leg * 1.5), sy * (hy - leg * 1.5),
                              -thick / 2.0 - (top - thick) / 2.0)))
        ents.append(EntitySpec(
            eid=len(ents), name="table%d" % t, shape="box",
            half=(hx, hy, thick), mass=0.0, friction=0.0, restitution=0.1,
            lin_damp=0.0, ang_damp=0.0, etype="static",
            pos=(cx, 0.0, top), role="table", parts=legs,
        ))
    n_obj = int(rng.integers(3, 7))
    for i in range(n_obj):
        h = float(rng.uniform(0.06, 0.14))
        ents.append(_body(rng, len(ents),
                          (float(rng.uniform(-1.4, 0.9)),
                           float(rng.uniform(-0.5, 0.5)),
                           float(rng.uniform(0.6, 1.1)) + h),
                          half=(h, h, h), shape=_shape_choice(rng),
                          mass=float(10 ** rng.uniform(-0.5, 0.3)),
                          friction=float(rng.uniform(0.3, 0.7)),
                          restitution=float(rng.uniform(0.0, 0.3))))
    # push the first dynamic body sideways so things slide off the table
    first = 2 if n_tables else 1
    acts = [_push(ents, first, (1, 0, 0), float(rng.uniform(6.0, 20.0)), 10,
                  int(rng.integers(10, 24)))]
    return _finish("furniture", seed, ents, acts)


def _ledge(rng, eid, x, y, z, hx, hy, thick=0.05):
    return EntitySpec(
        eid=eid, name="ledge%d" % eid, shape="box", half=(hx, hy, thick),
        mass=0.0, friction=0.0, restitution=0.1, lin_damp=0.0, ang_damp=0.0,
        etype="static", pos=(x, y, z), role="ledge",
    )


def family_stairs(seed: int) -> SceneSpec:
    """Bodies bounce down a flight of steps: the support height keeps changing."""
    rng = _rng(seed)
    ents = [_ground()]
    n_steps = int(rng.integers(4, 7))
    rise = float(rng.uniform(0.12, 0.2))
    run = float(rng.uniform(0.25, 0.4))
    width = float(rng.uniform(0.6, 1.0))
    for k in range(n_steps):
        h = rise * (n_steps - k)
        ents.append(EntitySpec(
            eid=len(ents), name="step%d" % k, shape="box",
            half=(run / 2.0, width / 2.0, h / 2.0),
            mass=0.0, friction=0.0, restitution=0.1, lin_damp=0.0, ang_damp=0.0,
            etype="static", pos=(-0.9 + k * run * 1.05, 0.0, h / 2.0),
        ))
    top = rise * n_steps
    for i in range(int(rng.integers(2, 5))):
        r = float(rng.uniform(0.07, 0.15))
        ents.append(_body(rng, len(ents),
                          (-0.9 + run * 0.5 + float(i) * run * 1.4,
                           float(rng.uniform(-0.2, 0.2)), top + r + 0.15),
                          half=(r, r, r), shape=_shape_choice(rng),
                          mass=float(10 ** rng.uniform(-0.6, 0.2)),
                          friction=float(rng.uniform(0.3, 0.7)),
                          restitution=float(rng.uniform(0.0, 0.3))))
    acts = [_push(ents, 1, (1, 0, 0), float(rng.uniform(8.0, 22.0)), 8,
                  int(rng.integers(8, 20)))]
    return _finish("stairs", seed, ents, acts)


def family_shelf(seed: int) -> SceneSpec:
    """Stacked shelves: bodies start on different levels and fall between them."""
    rng = _rng(seed)
    ents = [_ground()]
    levels = int(rng.integers(2, 4))
    hx = float(rng.uniform(0.5, 0.8))
    hy = float(rng.uniform(0.4, 0.6))
    step_h = float(rng.uniform(0.35, 0.55))
    eid = len(ents)
    for lv in range(levels):
        z = step_h * (lv + 1)
        # two side walls plus the board make a real shelf bay
        ents.append(_ledge(rng, eid, 0.0, 0.0, z, hx, hy, 0.04))
        eid += 1
        for sy in (-1, 1):
            ents.append(EntitySpec(
                eid=eid, name="wall%d%d" % (lv, sy), shape="box",
                half=(hx, 0.04, step_h / 2.0),
                mass=0.0, friction=0.0, restitution=0.1, lin_damp=0.0, ang_damp=0.0,
                etype="static", pos=(0.0, sy * (hy + 0.04), z - step_h / 2.0),
            ))
            eid += 1
    for i in range(int(rng.integers(3, 6))):
        lv = int(rng.integers(0, levels + 1))
        z = step_h * lv + (0.04 if lv else 0.0)
        r = float(rng.uniform(0.06, 0.13))
        ents.append(_body(rng, len(ents),
                          (float(rng.uniform(-hx * 0.6, hx * 0.6)),
                           float(rng.uniform(-hy * 0.5, hy * 0.5)), z + r + 0.02),
                          half=(r, r, r), shape=_shape_choice(rng),
                          mass=float(10 ** rng.uniform(-0.6, 0.2)),
                          friction=float(rng.uniform(0.3, 0.7)),
                          restitution=float(rng.uniform(0.0, 0.3))))
    acts = [_push(ents, 2, (1, 0, 0), float(rng.uniform(5.0, 16.0)), 6,
                  int(rng.integers(6, 18)))]
    return _finish("shelf", seed, ents, acts)


def family_ledge(seed: int) -> SceneSpec:
    """A platform with an open edge: bodies slide off and fall to the floor."""
    rng = _rng(seed)
    ents = [_ground()]
    h = float(rng.uniform(0.4, 0.9))
    hx = float(rng.uniform(0.4, 0.7))
    hy = float(rng.uniform(0.5, 0.9))
    ents.append(_ledge(rng, 1, 0.0, 0.0, h, hx, hy))
    n_obj = int(rng.integers(2, 5))
    for i in range(n_obj):
        r = float(rng.uniform(0.06, 0.14))
        ents.append(_body(rng, len(ents),
                          (float(rng.uniform(-hx * 0.6, hx * 0.2)),
                           float(rng.uniform(-hy * 0.5, hy * 0.5)), h + 0.05 + r),
                          half=(r, r, r), shape=_shape_choice(rng),
                          mass=float(10 ** rng.uniform(-0.6, 0.2)),
                          friction=float(rng.uniform(0.2, 0.6)),
                          restitution=float(rng.uniform(0.0, 0.3))))
    acts = [_push(ents, 2, (1, 0, 0), float(rng.uniform(6.0, 18.0)), 6,
                  int(rng.integers(6, 16)))]
    return _finish("ledge", seed, ents, acts)


BUILDERS = {
    "freefall": family_freefall,
    "collision": family_collision,
    "stack": family_stack,
    "scatter": family_scatter,
    "ramp": family_ramp,
    "counterfactual": family_counterfactual,
    "pile": family_pile,
    "stress": family_stress,
    "domino": family_domino,
    "table": family_table,
    "billiards": family_billiards,
    "bowling": family_bowling,
    "avalanche": family_avalanche,
    "gap": family_gap,
    "furniture": family_furniture,
    "stairs": family_stairs,
    "shelf": family_shelf,
    "ledge": family_ledge,
}

DEFAULT_WEIGHTS = {
    "freefall": 0.08,
    "collision": 0.22,
    "stack": 0.16,
    "scatter": 0.13,
    "ramp": 0.13,
    "counterfactual": 0.14,
    "pile": 0.14,
    "domino": 0.10,
    "table": 0.08,
    "billiards": 0.08,
    "bowling": 0.06,
    "avalanche": 0.06,
    "gap": 0.06,
    "furniture": 0.08,
    "stairs": 0.08,
    "shelf": 0.08,
    "ledge": 0.08,
}


def make_scene(family: str, seed: int) -> SceneSpec:
    if family not in BUILDERS:
        raise KeyError(f"unknown family {family!r}")
    spec = BUILDERS[family](int(seed))
    spec.seed = int(seed)
    if spec.n_entities > schema.MAX_ENTITIES:
        raise ValueError(f"scene {family}/{seed} has {spec.n_entities} entities")
    return spec


def sample_family(rng: np.random.Generator, families=None) -> str:
    fams = list((families or DEFAULT_WEIGHTS).keys())
    if families:
        return str(rng.choice(fams))
    w = np.array([DEFAULT_WEIGHTS[f] for f in fams], np.float64)
    return str(rng.choice(fams, p=w / w.sum()))
