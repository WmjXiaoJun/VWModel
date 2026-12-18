import numpy as np

from vwmodel import schema
from vwmodel.factory import qa
from vwmodel.factory.backends.base import Trajectory


def _traj(n=3, t=8, pos=None):
    static = np.zeros((n, schema.STATIC_DIM), np.float32)
    for i in range(n):
        static[i] = schema.build_static(mass=1.0, friction=0.5, restitution=0.0,
                                        lin_damp=0, ang_damp=0, etype="dynamic",
                                        half=(0.2, 0.2, 0.2), shape="box")
    p = np.zeros((t, n, 3), np.float32)
    p[..., 2] = 0.2
    p[:, 0, 0] += np.linspace(0, 1.0, t)
    if pos is not None:
        p = pos
    quat = np.zeros((t, n, 4), np.float32)
    quat[..., 0] = 1.0
    return Trajectory(static=static, pos=p, quat=quat, linvel=np.zeros_like(p),
                      angvel=np.zeros_like(p), action=np.zeros((t, n, 6), np.float32),
                      glob=np.zeros((t, schema.GLOB_DIM), np.float32),
                      mask=np.ones((t, n), bool), meta={})


def test_accepts_motion():
    res = qa.check(_traj())
    assert "dead_scene" not in " ".join(res.reasons)


def test_rejects_penetration():
    tr = _traj()
    tr.pos[:, 0, 2] = -0.5
    res = qa.check(tr)
    assert any(r.startswith("ground_penetration") for r in res.reasons)


def test_rejects_dead_scene():
    tr = _traj()
    tr.pos[:, :, 0] = 0.0
    res = qa.check(tr)
    assert any(r.startswith("dead_scene") for r in res.reasons)
