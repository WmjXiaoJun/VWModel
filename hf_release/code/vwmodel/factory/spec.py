"""Pure-data scene description shared by every physics backend."""
from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import List, Tuple

import numpy as np

Shape3 = Tuple[float, float, float]
Quat = Tuple[float, float, float, float]


@dataclass
class EntitySpec:
    eid: int
    name: str
    shape: str                      # box | sphere | cylinder
    half: Shape3
    mass: float
    friction: float
    restitution: float
    lin_damp: float
    ang_damp: float
    etype: str                      # dynamic | static | kinematic
    pos: Shape3
    quat: Quat = (1.0, 0.0, 0.0, 0.0)
    role: str = "body"              # body | ground | actuator
    # compound bodies: extra primitives rigidly attached to this one, given as
    # (shape, half extents, local offset).  The first primitive is `shape`/`half`.
    parts: list = field(default_factory=list)


@dataclass
class ActionSpec:
    """External force applied to one entity over a frame window.

    magnitude is Newtons for force backends; the legacy Blender backend
    interprets it as an actuator speed (see SceneSpec.action_mode).
    """

    eid: int
    direction: Shape3
    magnitude: float
    start_frame: int
    end_frame: int


@dataclass
class SceneSpec:
    seed: int
    family: str
    fps: int
    n_frames: int
    gravity: Shape3
    use_gravity: bool
    entities: List[EntitySpec] = field(default_factory=list)
    actions: List[ActionSpec] = field(default_factory=list)
    substeps: int = 10
    iterations: int = 20
    action_mode: str = "geom_actuator"
    pair_id: str = ""
    variant: str = "ref"

    @property
    def n_entities(self) -> int:
        return len(self.entities)

    def to_dict(self) -> dict:
        d = asdict(self)
        return d

    def write(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self.to_dict(), fh, indent=1)

    @staticmethod
    def load(path: str) -> "SceneSpec":
        with open(path, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        ents = [EntitySpec(**e) for e in d.pop("entities")]
        acts = [ActionSpec(**a) for a in d.pop("actions")]
        return SceneSpec(entities=ents, actions=acts, **d)


def rot_y(angle_rad: float) -> Quat:
    return (float(np.cos(angle_rad / 2)), 0.0, float(np.sin(angle_rad / 2)), 0.0)


def quat_axis_angle(axis, angle: float) -> Quat:
    a = np.asarray(axis, np.float64)
    a = a / max(np.linalg.norm(a), 1e-9)
    s = np.sin(angle / 2)
    return (float(np.cos(angle / 2)), float(a[0] * s), float(a[1] * s), float(a[2] * s))
