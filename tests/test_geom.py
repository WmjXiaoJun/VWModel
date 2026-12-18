import numpy as np

from vwmodel import geom


def test_quat_matrix_roundtrip():
    rng = np.random.default_rng(0)
    q = geom.quat_normalize(rng.normal(size=(50, 4)))
    m = geom.quat_to_matrix(q)
    q2 = geom.matrix_to_quat(m)
    d = np.abs((q * q2).sum(-1))
    assert np.all(d > 1 - 1e-5)


def test_geodesic_angle_sign_invariant():
    q = geom.quat_normalize(np.array([0.3, 0.5, -0.2, 0.4], np.float64))
    assert np.isclose(geom.geodesic_angle(q, -q), 0.0, atol=1e-6)
    assert np.isclose(geom.geodesic_angle(q, q), 0.0, atol=1e-6)


def test_exp_log_inverse():
    rng = np.random.default_rng(1)
    v = rng.normal(size=(20, 3)) * 0.3
    q = geom.quat_exp(v)
    back = geom.quat_log(q)
    np.testing.assert_allclose(back, v, atol=1e-6)


def test_angular_velocity_constant_spin():
    w = np.array([0.0, 0.0, 2.0])
    q0 = np.array([1.0, 0, 0, 0])
    q1 = geom.quat_exp(w * 0.5)
    est = geom.angular_velocity(q0, q1, 0.5)
    np.testing.assert_allclose(est, w, atol=1e-6)
