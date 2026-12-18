import numpy as np
import pytest

mujoco = pytest.importorskip("mujoco")

from vwmodel.factory import scenes
from vwmodel.factory.backends.mujoco_backend import MujocoBackend


def test_same_spec_is_byte_identical():
    spec = scenes.make_scene("collision", 4242)
    a = MujocoBackend().rollout([spec])[0]
    b = MujocoBackend().rollout([spec])[0]
    for key in ("pos", "quat", "linvel", "angvel", "action"):
        assert np.array_equal(getattr(a, key), getattr(b, key)), key


def test_rebuild_from_json():
    import json
    import tempfile

    from vwmodel.factory.spec import SceneSpec

    spec = scenes.make_scene("stack", 7)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        spec.write(fh.name)
        back = SceneSpec.load(fh.name)
    a = MujocoBackend().rollout([spec])[0]
    b = MujocoBackend().rollout([back])[0]
    np.testing.assert_array_equal(a.pos, b.pos)
