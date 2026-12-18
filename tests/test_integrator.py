import numpy as np
import torch

from vwmodel.models import integrator as ig


def test_exp_map_sign():
    w = torch.tensor([[0.0, 0.0, 1.57]])
    q = ig.quat_exp(w * 0.5)
    m = ig.quat_to_matrix(q)[0].numpy()
    np.testing.assert_allclose(m, np.array([[np.cos(0.785), -np.sin(0.785), 0],
                                            [np.sin(0.785), np.cos(0.785), 0],
                                            [0, 0, 1]]), atol=1e-5)


def test_integrate_free_fall():
    pos = torch.zeros(1, 1, 3)
    pos[..., 2] = 5.0
    quat = torch.tensor([[[1.0, 0, 0, 0]]])
    lin = torch.zeros(1, 1, 3)
    ang = torch.zeros(1, 1, 3)
    dv = torch.tensor([[[0.0, 0.0, -9.81 / 60.0]]])
    dw = torch.zeros(1, 1, 3)
    p2, q2, v2, _ = ig.integrate(pos, quat, lin, ang, dv, dw, dt=1 / 60)
    assert abs(float(v2[0, 0, 2]) + 9.81 / 60) < 1e-6
    assert abs(float(p2[0, 0, 2]) - (5.0 - 9.81 / 7200)) < 1e-6
    np.testing.assert_allclose(q2[0, 0].numpy(), np.array([1, 0, 0, 0]), atol=1e-6)


def test_geodesic_angle_torch():
    a = torch.tensor([[1.0, 0, 0, 0]])
    b = torch.tensor([[-1.0, 0, 0, 0]])
    assert float(ig.geodesic_angle(a, b)) < 1e-5
