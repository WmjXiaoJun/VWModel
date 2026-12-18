"""Canonical tensor contract for the entity-vector world model.

This module is the single source of truth for every dimension, index and
normalisation used anywhere in the project.  If a number here disagrees with
the whitepaper, this file wins (see design doc section 4).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

SCHEMA_VERSION = "1.0"

# build_static stores log1p(mass)/log1p(MASS_MAX); this is the denominator
MASS_LOG = float(np.log1p(20.0))

# ---------------------------------------------------------------- versioning --
# 1.0: box / sphere / cylinder (14 static dims)
# 1.1: + capsule                (15 static dims)
# note: MuJoCo has no cone geom type, so a cone would need a mesh asset -- deferred
# Selected at import time so old shards and checkpoints keep working:
#   set VWMODEL_SCHEMA=1.1 before running to train the wider schema.
SCHEMA_VERSION = __import__("os").environ.get("VWMODEL_SCHEMA", "1.0")
_IS_V11 = SCHEMA_VERSION.startswith("1.1")

# ---------------------------------------------------------------- constants --
STATIC_DIM = 15 if _IS_V11 else 14
DYN_DIM = 13
GLOB_DIM = 7
ACTION_DIM = 6
ROT6_DIM = 6

ENTITY_TYPES = ("dynamic", "static", "kinematic")
SHAPES = (("box", "sphere", "cylinder", "capsule")
          if _IS_V11 else ("box", "sphere", "cylinder"))
FAMILIES = ("freefall", "collision", "stack", "scatter", "ramp", "counterfactual")

# static slice layout
S_LOG_MASS = 0
S_FRICTION = 1
S_RESTITUTION = 2
S_LIN_DAMP = 3
S_ANG_DAMP = 4
S_TYPE = slice(5, 8)          # dynamic, static, kinematic
S_HALF = slice(8, 11)         # half extents xyz
S_SHAPE = slice(11, 11 + len(SHAPES))   # one-hot over SHAPES


def activate(version: str) -> str:
    """Switch the module to a schema version in-place.

    A checkpoint records which static width it was trained with; the API calls
    this so a caller never has to set VWMODEL_SCHEMA by hand.
    """
    global SCHEMA_VERSION, _IS_V11, STATIC_DIM, SHAPES, S_SHAPE
    version = "1.1" if str(version).startswith("1.1") else "1.0"
    _IS_V11 = version == "1.1"
    SCHEMA_VERSION = version
    STATIC_DIM = 15 if _IS_V11 else 14
    SHAPES = (("box", "sphere", "cylinder", "capsule") if _IS_V11
              else ("box", "sphere", "cylinder"))
    S_SHAPE = slice(11, 11 + len(SHAPES))
    import os
    os.environ["VWMODEL_SCHEMA"] = version
    return version

# dynamic slice layout
D_POS = slice(0, 3)
D_QUAT = slice(3, 7)          # wxyz
D_VEL = slice(7, 10)
D_OMEGA = slice(10, 13)

# global slice layout
G_GRAVITY = slice(0, 3)
G_DT = 3
G_USE_GRAVITY = 4
G_PHASE = 5
G_N_FRAC = 6

# sampling domains (used for normalisation and for the scene generators)
MASS_MIN, MASS_MAX = 0.1, 20.0
HALF_MIN, HALF_MAX = 0.05, 0.6      # sampling domain for bodies
HALF_SCALE = 16.0                   # normalisation scale (must cover the 15 m half ground)
FRICTION_RANGE = (0.0, 1.0)
RESTITUTION_RANGE = (0.0, 0.95)
DAMPING_VALUES = (0.0, 0.1, 0.5)

MAX_ENTITIES = 32   # padding width; the model itself is set-based and size agnostic

assert STATIC_DIM in (14, 15) and DYN_DIM == 13 and GLOB_DIM == 7 and ACTION_DIM == 6
assert S_SHAPE.stop == STATIC_DIM and S_TYPE.stop == 5 + 3
assert S_HALF.stop == 11 and D_OMEGA.stop == 13


def statics_empty(n: int) -> np.ndarray:
    return np.zeros((n, STATIC_DIM), np.float32)


def build_static(
    *,
    mass: float,
    friction: float,
    restitution: float,
    lin_damp: float,
    ang_damp: float,
    etype: str,
    half: tuple[float, float, float],
    shape: str,
) -> np.ndarray:
    """Pack one entity's immutable attributes into the canonical 14-D vector."""
    s = np.zeros(STATIC_DIM, np.float32)
    s[S_LOG_MASS] = np.log1p(max(mass, 0.0)) / np.log1p(MASS_MAX)
    s[S_FRICTION] = np.clip(friction, 0.0, 1.0)
    s[S_RESTITUTION] = np.clip(restitution, 0.0, 0.95)
    s[S_LIN_DAMP] = lin_damp / 0.5
    s[S_ANG_DAMP] = ang_damp / 0.5
    s[S_TYPE.start + ENTITY_TYPES.index(etype)] = 1.0
    s[S_HALF] = np.asarray(half, np.float32) / HALF_SCALE
    s[S_SHAPE.start + SHAPES.index(shape)] = 1.0
    return s


def mass_from_static(s_log_mass):
    """Inverse of the packing above: the field is *normalised* log1p(mass).

    Reading it back as exp(x) silently rescales every mass; a downstream
    analytic F/m term then mismatches by a large factor (measured: the model
    learned to cancel the term and predicted negative velocities).
    """
    import numpy as np

    return np.expm1(np.clip(s_log_mass, 0.0, 1.0) * np.log1p(MASS_MAX))


def build_glob(gravity, dt: float, use_gravity: bool, phase: float, n_frac: float) -> np.ndarray:
    g = np.zeros(GLOB_DIM, np.float32)
    g[G_GRAVITY] = np.asarray(gravity, np.float32) / 9.81
    g[G_DT] = dt * 60.0
    g[G_USE_GRAVITY] = float(bool(use_gravity))
    g[G_PHASE] = phase
    g[G_N_FRAC] = n_frac
    return g


CHANNELS = (
    ("pos", D_POS, "m"),
    ("quat", D_QUAT, "-"),
    ("linvel", D_VEL, "m/s"),
    ("angvel", D_OMEGA, "rad/s"),
)


@dataclass(frozen=True)
class Normaliser:
    """Per-channel mu/sigma for a full 13-D dynamic vector (shape [..., 13])."""

    mu: np.ndarray
    sigma: np.ndarray

    def normalise(self, x: np.ndarray) -> np.ndarray:
        return (x - self.mu) / self.sigma

    def denormalise(self, x: np.ndarray) -> np.ndarray:
        return x * self.sigma + self.mu
