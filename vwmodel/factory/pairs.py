"""Counterfactual pairs: identical initial state, one physical parameter changed.

This is the data contract of Stage 3 (design doc 8).  The reference and the
counterfactual share geometry, poses and actions, so any difference in the
resulting trajectory is attributable to the parameter that was changed.
"""
from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np

from vwmodel import schema
from vwmodel.factory import scenes
from vwmodel.factory.spec import SceneSpec

VARIANTS = ("mass", "friction", "gravity")


def apply_variant(spec: SceneSpec, variant: str, rng: np.random.Generator) -> SceneSpec:
    cf = copy.deepcopy(spec)
    cf.variant = variant
    if variant == "mass":
        k = 4.0 if rng.random() < 0.5 else 0.25
        for e in cf.entities:
            if e.etype == "dynamic":
                e.mass = float(np.clip(e.mass * k, schema.MASS_MIN, schema.MASS_MAX))
        cf.variant = "mass_up" if k > 1 else "mass_down"
    elif variant == "friction":
        up = rng.random() < 0.5
        for e in cf.entities:
            if e.etype == "dynamic":
                e.friction = float(np.clip(e.friction * (3.0 if up else 0.0), 0.0, 1.0))
        cf.variant = "friction_up" if up else "friction_down"
    elif variant == "gravity":
        zero = rng.random() < 0.5
        cf.gravity = (0.0, 0.0, 0.0) if zero else (0.0, 0.0, -19.62)
        cf.use_gravity = not zero
        cf.variant = "gravity_zero" if zero else "gravity_up"
    else:
        raise KeyError(variant)
    return cf


def make_pair(family: str, seed: int, variants=VARIANTS):
    """Returns [ref, cf...] for one base scene."""
    base_families = [f for f in ("collision", "scatter", "ramp", "stack", "freefall")
                     if f != "counterfactual"]
    family = family if family in base_families else "collision"
    spec = scenes.make_scene(family, seed)
    spec.family = "pair"
    spec.pair_id = f"{family}-{seed}"
    spec.variant = "ref"
    out = [spec]
    for v in variants:
        rng = np.random.default_rng((seed * 131 + len(v) * 17) % (2 ** 31))
        out.append(apply_variant(spec, v, rng))
    return out
