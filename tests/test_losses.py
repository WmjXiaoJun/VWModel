"""Tests for the long-horizon loss fix.

The legacy objective clamps normalised squared errors at 16 and multiplies
horizon h by gamma**h.  At h=60 the position error is ~100x the per-step
sigma, so every late term was clamped *and* discounted: the model was never
actually trained on the 1-2 second errors the benchmark reports.  These tests
pin both the old behaviour (for reproducibility) and the new non-saturating
objective.
"""
import torch

from vwmodel.train.losses import dynamics_loss


def _batch(last_err=0.25):
    b, h, n = 2, 5, 3
    pos = torch.zeros(b, h, n, 3)
    target = pos.clone()
    target[:, -1, :, 0] = last_err
    quat = torch.zeros(b, h, n, 4)
    quat[..., 0] = 1.0
    lin = torch.zeros(b, h, n, 3)
    ang = torch.zeros(b, h, n, 3)
    pred = {"pos": pos, "quat": quat, "linvel": lin, "angvel": ang}
    tgt = {"pos": target, "quat": quat.clone(), "linvel": lin.clone(),
           "angvel": ang.clone()}
    mask = torch.ones(b, n, dtype=torch.bool)
    sigma = torch.ones(13)
    sigma[0:3] = 2.0
    sigma[7:10] = 1.0
    sigma[10:13] = 1.0
    return pred, tgt, mask, sigma


def test_legacy_clamp_has_zero_position_gradient_at_late_horizon():
    pred, tgt, mask, sigma = _batch()
    pred["pos"].requires_grad_(True)
    # 0.25 m vs pos_scale 0.01 -> sq = 625 >> 16.  Late term is clamped.
    loss, _ = dynamics_loss(pred, tgt, mask, sigma, gamma=0.85,
                            pos_scale=0.01, loss_mode="clamp")
    loss.backward()
    assert pred["pos"].grad.abs().max().item() == 0.0


def test_huber_keeps_position_gradient_at_late_horizon():
    pred, tgt, mask, sigma = _batch()
    pred["pos"].requires_grad_(True)
    loss, terms = dynamics_loss(pred, tgt, mask, sigma, gamma=0.85,
                                pos_scale=0.01, loss_mode="huber",
                                horizon_mode="uniform", horizon_scale="sqrt")
    loss.backward()
    assert torch.isfinite(loss).all()
    assert pred["pos"].grad.abs().max().item() > 0.0
    assert all(torch.isfinite(torch.tensor(v)).all() for v in terms.values())


def test_uniform_horizon_weight_gives_late_step_more_gradient():
    grads = {}
    for mode in ("gamma", "uniform"):
        pred, tgt, mask, sigma = _batch()
        pred["pos"].requires_grad_(True)
        loss, _ = dynamics_loss(pred, tgt, mask, sigma, gamma=0.5,
                                pos_scale=0.01, loss_mode="huber",
                                horizon_mode=mode, horizon_scale="none")
        loss.backward()
        grads[mode] = pred["pos"].grad[:, -1].abs().sum().item()
    # gamma=0.5 over 5 steps gives the last step weight 0.5^4 = 1/16
    assert grads["uniform"] > 8.0 * grads["gamma"]


def test_horizon_scale_sqrt_uses_wider_scale_later():
    pred, tgt, mask, sigma = _batch(last_err=0.01)
    _, terms_none = dynamics_loss(pred, tgt, mask, sigma, pos_scale=0.01,
                                  loss_mode="huber", horizon_mode="uniform",
                                  horizon_scale="none")
    _, terms_sqrt = dynamics_loss(pred, tgt, mask, sigma, pos_scale=0.01,
                                  loss_mode="huber", horizon_mode="uniform",
                                  horizon_scale="sqrt")
    # sqrt(h) widens the normalisation window at h=5 (5x wider than h=1), so
    # the same raw error is normalised down instead of saturating.
    assert terms_sqrt["pos"] < terms_none["pos"]
