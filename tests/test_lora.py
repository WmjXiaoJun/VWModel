"""LoRA zero-init identity and merge equivalence on a small WorldModel."""
import torch

from vwmodel import schema
from vwmodel.models.lora import add_lora, lora_state_dict, merge_lora_
from vwmodel.models.world_model import WorldModel


def _inputs(b=2, n=4):
    static = torch.zeros(b, n, schema.STATIC_DIM)
    static[..., schema.S_TYPE.start] = 1.0
    static[..., schema.S_HALF] = 0.05 / schema.HALF_SCALE
    pos = torch.randn(b, n, 3) * 0.5
    quat = torch.zeros(b, n, 4); quat[..., 0] = 1.0
    lin = torch.randn(b, n, 3) * 0.5
    ang = torch.randn(b, n, 3)
    act = torch.randn(b, n, 6)
    glob = torch.zeros(b, schema.GLOB_DIM)
    glob[:, schema.G_DT] = 1.0
    glob[:, schema.G_USE_GRAVITY] = 1.0
    glob[:, schema.G_GRAVITY.start + 2] = -1.0
    mask = torch.ones(b, n, dtype=torch.bool)
    return static, pos, quat, lin, ang, act, glob, mask


def _run(m, args):
    with torch.no_grad():
        return {k: v.clone() for k, v in m(*args).items()}


def test_lora_zero_init_and_merge():
    torch.manual_seed(0)
    m = WorldModel(d=32, layers=2, heads=4, inducing=4).eval()
    args = _inputs()
    base = _run(m, args)
    n_wrapped, trainable, total = add_lora(m, rank=4)
    assert n_wrapped > 0 and 0 < trainable < total
    zero = _run(m, args)
    for k in ("pos", "quat", "linvel", "angvel"):
        assert torch.allclose(base[k], zero[k], atol=1e-5), k
    assert any("lora_" in k for k in lora_state_dict(m))
    wrapped = [mod for mod in m.modules() if mod.__class__.__name__ == "LoRALinear"][0]
    with torch.no_grad():
        wrapped.lora_B.normal_(0.0, 0.01)
    changed = _run(m, args)
    assert any(float((base[k] - changed[k]).abs().max()) > 1e-4 for k in base)
    merge_lora_(m)
    merged = _run(m, args)
    for k in ("pos", "quat", "linvel", "angvel"):
        assert torch.allclose(changed[k], merged[k], atol=2e-5), k
    assert not any("lora_" in k for k in m.state_dict())
