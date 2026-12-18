"""Unit tests for explicit support geometry features and gate=0 warm-start."""
import numpy as np
import torch

from vwmodel import schema
from vwmodel.models.pair_features import (
    D_GAP, D_MASS, D_N, GEOM_DIM, S_ARM, S_COUNT, S_FRICTION, S_GAP, S_GRAV_N,
    S_N, S_TORQUE, pair_geometry,
)


def _identity_quat(b, n):
    q = torch.zeros(b, n, 4)
    q[..., 0] = 1.0
    return q


def _static_row(etype, half, friction=0.5):
    return schema.build_static(mass=1.0, friction=friction, restitution=0.0,
                               lin_damp=0.0, ang_damp=0.0, etype=etype,
                               half=half, shape="box")


def test_support_geometry_for_box_on_floor():
    schema.activate("1.1")
    try:
        ground = _static_row("static", (2.0, 2.0, 0.05))
        box = _static_row("dynamic", (0.1, 0.1, 0.1))
        static = torch.from_numpy(np.stack([ground, box])[None].astype(np.float32))
        pos = torch.tensor([[[0.0, 0.0, -0.05], [0.0, 0.0, 0.10]]])
        quat = _identity_quat(1, 2)
        lin = torch.zeros(1, 2, 3)
        glob = torch.zeros(1, schema.GLOB_DIM)
        glob[0, schema.G_GRAVITY.start] = 0.0
        glob[0, schema.G_GRAVITY.start + 2] = -1.0
        glob[0, schema.G_USE_GRAVITY] = 1.0
        mask = torch.ones(1, 2, dtype=torch.bool)

        g = pair_geometry(static, pos, quat, lin, glob, mask)
        assert g.shape == (1, 2, GEOM_DIM)
        # static entities get no residual; padded rows must also be zero
        assert g[0, 0].abs().sum().item() == 0.0
        s = g[0, 1]
        assert abs(float(s[S_GAP])) < 1e-3, "resting box should have gap ~ 0"
        # normal points from the support patch towards the box (+z in world/local)
        assert abs(float(s[S_N][2]) - 1.0) < 1e-3
        assert s[S_N][:2].abs().max().item() < 1e-4
        # contact arm = contact point (z=0) - box centre (z=0.1); stored x2
        assert abs(float(s[S_ARM][2]) + 0.2) < 1e-3
        assert float(s[S_FRICTION]) == 0.5
        # gravity is -z, normal is +z
        assert abs(float(s[S_GRAV_N]) + 1.0) < 1e-3
        assert float(s[S_TORQUE].abs().max()) < 1e-4
        assert float(s[S_COUNT]) > 0.0
    finally:
        schema.activate("1.0")


def test_dynamic_neighbour_gap_and_masked_rows():
    schema.activate("1.1")
    try:
        ground = _static_row("static", (2.0, 2.0, 0.05))
        box = _static_row("dynamic", (0.1, 0.1, 0.1))
        static = torch.from_numpy(np.stack([ground, box, box])[None].astype(np.float32))
        pos = torch.tensor([[[0.0, 0.0, -0.05], [0.0, 0.0, 0.10],
                             [0.5, 0.0, 0.10]]])
        quat = _identity_quat(1, 3)
        lin = torch.zeros(1, 3, 3)
        glob = torch.zeros(1, schema.GLOB_DIM)
        glob[0, schema.G_GRAVITY.start + 2] = -1.0
        glob[0, schema.G_USE_GRAVITY] = 1.0
        mask = torch.tensor([[True, True, True]])
        g = pair_geometry(static, pos, quat, lin, glob, mask)
        # box 0's nearest dynamic neighbour is 0.5 m away along +x: gap 0.3 m
        d = g[0, 1]
        assert abs(float(d[D_GAP]) - min(0.3 / 0.2, 1.0)) < 1e-3
        # neighbour is at +x, so the normal from its surface to i points -x
        assert float(d[D_N][0]) < -0.99
        assert float(d[D_MASS]) == 0.0   # equal mass
        # no dynamic partner when the other entity is masked
        mask2 = torch.tensor([[True, True, False]])
        g2 = pair_geometry(static, pos, quat, lin, glob, mask2)
        assert g2[0, 1, 14:].abs().sum().item() == 0.0
        # padded row itself has zero features
        assert g2[0, 2].abs().sum().item() == 0.0
    finally:
        schema.activate("1.0")


def test_zero_gate_warm_start_from_no_geometry_checkpoint():
    schema.activate("1.1")
    try:
        from vwmodel.models.world_model import WorldModel

        torch.manual_seed(0)
        base = WorldModel(d=32, layers=2, heads=4, inducing=4, use_geom=False).eval()
        geo = WorldModel(d=32, layers=2, heads=4, inducing=4, use_geom=True).eval()
        missing, unexpected = geo.load_state_dict(base.state_dict(), strict=False)
        assert not unexpected
        assert all(k.startswith("geom_") for k in missing)
        assert float(geo.geom_gate.detach().abs()) == 1.0
        assert float(geo.geom_nn[-1].weight.detach().abs().sum()) == 0.0

        b, n = 2, 5
        static = torch.zeros(b, n, schema.STATIC_DIM)
        static[..., schema.S_TYPE.start] = 1.0
        static[..., schema.S_HALF] = 0.1 / schema.HALF_SCALE
        static[0, 0, schema.S_TYPE.start] = 0.0
        static[0, 0, schema.S_TYPE.start + 1] = 1.0
        static[1, 0, schema.S_TYPE.start] = 0.0
        static[1, 0, schema.S_TYPE.start + 1] = 1.0
        pos = torch.randn(b, n, 3) * 0.2
        pos[..., 2] += 0.3
        quat = _identity_quat(b, n)
        lin = torch.randn(b, n, 3) * 0.1
        ang = torch.randn(b, n, 3) * 0.1
        action = torch.zeros(b, n, schema.ACTION_DIM)
        glob = torch.zeros(b, schema.GLOB_DIM)
        glob[:, schema.G_DT] = 1.0
        glob[:, schema.G_GRAVITY.start + 2] = -1.0
        mask = torch.ones(b, n, dtype=torch.bool)

        with torch.no_grad():
            o1 = base(static, pos, quat, lin, ang, action, glob, mask)
            o2 = geo(static, pos, quat, lin, ang, action, glob, mask)
        for key in ("pos", "quat", "linvel", "angvel", "dv", "dw"):
            assert torch.allclose(o1[key], o2[key], atol=1e-6), key

        # zero-initialised output layer must still receive gradient on step 1
        geo.zero_grad()
        loss = geo(static, pos, quat, lin, ang, action, glob, mask)["pos"].pow(2).mean()
        loss.backward()
        assert float(geo.geom_nn[-1].weight.grad.detach().abs().sum()) > 0.0
    finally:
        schema.activate("1.0")
