import numpy as np
import pytest

from vwmodel import schema


def test_dims():
    assert schema.STATIC_DIM == 14
    assert schema.DYN_DIM == 13
    assert schema.GLOB_DIM == 7
    assert schema.ACTION_DIM == 6


def test_static_roundtrip():
    s = schema.build_static(mass=2.0, friction=0.4, restitution=0.5, lin_damp=0.0,
                            ang_damp=0.0, etype="dynamic", half=(0.2, 0.3, 0.4), shape="box")
    assert s.shape == (schema.STATIC_DIM,)
    assert s[schema.S_TYPE.start] == 1.0          # dynamic
    assert s[schema.S_SHAPE.start] == 1.0         # box
    np.testing.assert_allclose(s[schema.S_HALF], np.array([0.2, 0.3, 0.4]) / schema.HALF_SCALE)
    assert np.isclose(s[schema.S_FRICTION], 0.4)


def test_glob():
    g = schema.build_glob((0, 0, -9.81), 1 / 60, True, 0.5, 0.25)
    assert g.shape == (schema.GLOB_DIM,)
    assert np.isclose(g[schema.G_GRAVITY][2], -1.0)


def test_normaliser_roundtrip():
    mu = np.zeros(schema.DYN_DIM, np.float32)
    sg = np.linspace(1, 2, schema.DYN_DIM).astype(np.float32)
    n = schema.Normaliser(mu=mu, sigma=sg)
    x = np.ones(schema.DYN_DIM, np.float32) * 3.0
    np.testing.assert_allclose(n.denormalise(n.normalise(x)), x, rtol=1e-6)
