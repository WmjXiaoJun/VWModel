"""Backend protocol: everything above this line is engine agnostic."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from vwmodel import schema
from vwmodel.factory.spec import SceneSpec


@dataclass
class Trajectory:
    static: np.ndarray                 # [N, 14]
    pos: np.ndarray                    # [T, N, 3]
    quat: np.ndarray                   # [T, N, 4] wxyz
    linvel: np.ndarray                 # [T, N, 3]
    angvel: np.ndarray                 # [T, N, 3]
    action: np.ndarray                 # [T, N, 6]
    glob: np.ndarray                   # [T, 7]
    mask: np.ndarray                   # [T, N] bool
    meta: dict = field(default_factory=dict)

    def validate(self) -> "Trajectory":
        n = self.static.shape[0]
        assert self.static.shape == (n, schema.STATIC_DIM), self.static.shape
        for name in ("pos", "linvel", "angvel"):
            arr = getattr(self, name)
            assert arr.ndim == 3 and arr.shape[1:] == (n, 3), (name, arr.shape)
        assert self.quat.shape[1:] == (n, 4), self.quat.shape
        assert self.action.shape[1:] == (n, schema.ACTION_DIM), self.action.shape
        assert self.glob.shape[1] == schema.GLOB_DIM, self.glob.shape
        assert self.mask.shape == self.pos.shape[:2], self.mask.shape
        for arr in (self.pos, self.quat, self.linvel, self.angvel, self.action, self.glob):
            if not np.all(np.isfinite(arr)):
                raise ValueError("non finite values in trajectory")
        return self


class Backend(Protocol):
    name: str

    def rollout(self, specs: list[SceneSpec]) -> list[Trajectory]: ...
