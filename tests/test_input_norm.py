"""The optional input whitening must be exactly foldable into a warm start."""
import torch

from vwmodel import schema
from vwmodel.models.world_model import WorldModel, input_scale_vector


def _inputs(b=2, n=4):
    static = torch.zeros(b, n, schema.STATIC_DIM)
    static[..., schema.S_TYPE.start] = 1.0
    static[..., schema.S_HALF] = 0.1 / schema.HALF_SCALE
    pos = torch.randn(b, n, 3) * 0.5
    quat = torch.zeros(b, n, 4)
    quat[..., 0] = 1.0
    lin = torch.randn(b, n, 3) * 0.5
    ang = torch.randn(b, n, 3) * 1.0
    act = torch.randn(b, n, 6) * 10.0
    glob = torch.zeros(b, schema.GLOB_DIM)
    glob[:, schema.G_DT] = 1.0
    glob[:, schema.G_GRAVITY.start + 2] = -1.0
    mask = torch.ones(b, n, dtype=torch.bool)
    return static, pos, quat, lin, ang, act, glob, mask


def test_input_scale_layout_and_values():
    s = input_scale_vector()
    assert s.shape[0] == schema.STATIC_DIM + 3 + 6 + 3 + 3 + schema.ACTION_DIM
    assert float(s[schema.S_HALF.start]) == float(schema.HALF_SCALE)
    # the action block must be non-trivially compressed (was O(100 N))
    assert float(s[-1]) < 0.1


def test_folded_whitening_is_equivalent_warm_start():
    torch.manual_seed(0)
    base = WorldModel(d=32, layers=2, heads=4, inducing=4, input_norm=False).eval()
    whitened = WorldModel(d=32, layers=2, heads=4, inducing=4, input_norm=True).eval()
    whitened.load_state_dict(base.state_dict(), strict=False)
    with torch.no_grad():
        whitened.entity_in[0].weight.div_(whitened.input_scale.unsqueeze(0))
    args = _inputs()
    with torch.no_grad():
        a = base(*args)
        b = whitened(*args)
    for key in ("pos", "quat", "linvel", "angvel", "dv", "dw", "contact_logit"):
        assert torch.allclose(a[key], b[key], atol=1e-5), key
