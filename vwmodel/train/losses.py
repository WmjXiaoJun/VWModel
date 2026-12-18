"""Physics-aware losses (design doc 7.2)."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from vwmodel import schema
from vwmodel.models import integrator as ig


def channel_scale(sigma: torch.Tensor, device, pos_scale: float | None = None) -> dict:
    s = sigma.to(device)
    pos = s[schema.D_POS].mean().clamp_min(1e-3)
    if pos_scale is not None:
        pos = torch.tensor(float(pos_scale), device=device).clamp_min(1e-3)
    return {
        "pos": pos,
        "lin": s[schema.D_VEL].mean().clamp_min(1e-3),
        "ang": s[schema.D_OMEGA].mean().clamp_min(1e-3),
    }


def entity_weight_from_action(action, default: float = 1.0, acted: float = 20.0):
    """Upweight the bodies that actually receive a force.

    The loss averages over every entity, and in a pusher scene only one body is
    driven; without this the action gradient is diluted by the passive bodies.
    """
    if action is None:
        return None
    mag = action.abs().amax(dim=(1, 3))            # [B,N] peak force over the window
    return default + (acted - default) * (mag > 1.0).float()


def acted_dv_loss(pred, target, batch, scale: float = 1.5, cap: float = 64.0):
    """Supervise the velocity increment of the bodies that receive a force.

    The rollout loss averages over every entity, so in a 32-entity scene the one
    body a push acts on contributes 1/32 of the gradient and the model settles on
    "barely move".  This term looks only at the driven bodies and normalises by a
    fixed velocity scale, so the force->acceleration law is supervised directly.
    """
    if "dv" not in pred or batch is None or "action" not in batch:
        return torch.zeros((), device=pred["pos"].device), 0.0
    lin0 = batch["linvel"][:, :-1]
    true_dv = target["linvel"] - lin0
    if true_dv.shape != pred["dv"].shape:
        n = min(true_dv.shape[1], pred["dv"].shape[1])
        true_dv = true_dv[:, :n]
        pred = {**pred, "dv": pred["dv"][:, :n]}
    acted = (batch["action"][:, :-1].abs().amax(dim=-1) > 1.0).float()
    acted = acted[:, :true_dv.shape[1]]
    w = acted * batch["entity_mask"][:, None, :].float()
    err = torch.clamp(((pred["dv"] - true_dv) ** 2).sum(-1) / scale ** 2, max=cap)
    val = (err * w).sum() / w.sum().clamp_min(1.0)
    return val, float(val.detach())


def _huber_from_sq(sq: torch.Tensor, delta: float = 1.0) -> torch.Tensor:
    """Scaled Huber loss of a normalised vector norm, given its squared norm.

    ``sq`` is ||error / scale||^2.  For small errors this equals sq (the old
    squared loss); for norm > delta it becomes linear.  Unlike clamp(sq, 16)
    it never saturates, so a long rollout keeps sending gradient to late steps.
    """
    norm = torch.sqrt(sq.clamp_min(0.0) + 1e-12)
    return torch.where(norm <= delta, sq, 2.0 * delta * norm - delta * delta)


def dynamics_loss(pred, target, mask, sigma, gamma: float = 0.85, weights=None,
                  pos_scale: float | None = None, entity_weight=None,
                  loss_mode: str = "clamp", horizon_mode: str = "gamma",
                  horizon_scale: str = "none", huber_delta: float = 1.0,
                  horizon_alpha: float = 0.75):
    """Multi-step masked, per-channel normalised rollout loss.

    pred/target: [B,H,N,*]; mask: [B,N]; sigma: dyn sigma vector.
    """
    w = {"pos": 1.0, "rot": 0.5, "lin": 1.0, "ang": 0.2}
    w.update(weights or {})
    sc = channel_scale(sigma, pred["pos"].device, pos_scale)
    m = mask[:, None, :, None].float()
    if entity_weight is not None:
        m = m * entity_weight[:, None, :, None]
    b, h = pred["pos"].shape[:2]
    # Horizon weighting.  "gamma" is the legacy objective: 0.85^h puts ~99% of
    # the weight in the first ~30 steps and leaves 1-2 s errors unoptimised.
    if horizon_mode == "gamma":
        denom = (gamma ** torch.arange(h, device=mask.device, dtype=torch.float32)).unsqueeze(0)
    elif horizon_mode == "uniform":
        denom = torch.ones((1, h), device=mask.device, dtype=torch.float32)
    else:
        raise ValueError(f"unknown horizon_mode: {horizon_mode}")

    # Errors grow with horizon.  Normalising by the per-step sigma at h=60
    # makes almost every position term exceed the old 4-sigma clamp; sqrt(h)
    # follows the random-walk spread and keeps the Huber threshold meaningful.
    if loss_mode == "clamp":
        hf = torch.ones((1, 1, 1, 1), device=mask.device, dtype=torch.float32)
    elif horizon_scale == "sqrt":
        hf = torch.sqrt(torch.arange(1, h + 1, device=mask.device, dtype=torch.float32))
        hf = hf.view(1, h, 1, 1)
    elif horizon_scale == "linear":
        hf = torch.arange(1, h + 1, device=mask.device, dtype=torch.float32)
        hf = hf.view(1, h, 1, 1)
    elif horizon_scale == "power":
        # Empirical error growth on the frozen bench is ~h^1.34; an exponent
        # of 0.75 brings long-band normalised errors from ~100s to ~6 without
        # letting the handful of worst pile episodes dominate the gradient.
        hf = (torch.arange(1, h + 1, device=mask.device, dtype=torch.float32) + 1.0) ** horizon_alpha
        hf = hf.view(1, h, 1, 1)
    elif horizon_scale == "none":
        hf = torch.ones((1, 1, 1, 1), device=mask.device, dtype=torch.float32)
    else:
        raise ValueError(f"unknown horizon_scale: {horizon_scale}")
    total = 0.0
    terms = {}
    sq_pos = ((pred["pos"] - target["pos"]) ** 2).sum(-1, keepdim=True) / (sc["pos"] * hf) ** 2
    sq_rot = (ig.geodesic_angle(pred["quat"], target["quat"])[..., None]) ** 2 / (0.05 * hf) ** 2
    sq_lin = ((pred["linvel"] - target["linvel"]) ** 2).sum(-1, keepdim=True) / sc["lin"] ** 2
    sq_ang = ((pred["angvel"] - target["angvel"]) ** 2).sum(-1, keepdim=True) / sc["ang"] ** 2
    if loss_mode == "clamp":
        # Legacy objective, kept verbatim so historical checkpoints/report
        # numbers stay reproducible.  It saturates at 4 sigma (4.7 cm for the
        # position channel), which killed the late-horizon gradient.
        cap = 16.0
        err_pos = torch.clamp(sq_pos, max=cap)
        err_rot = torch.clamp(sq_rot, max=cap)
        err_lin = torch.clamp(sq_lin, max=cap)
        err_ang = torch.clamp(sq_ang, max=cap)
    elif loss_mode == "huber":
        err_pos = _huber_from_sq(sq_pos, huber_delta)
        err_rot = _huber_from_sq(sq_rot, huber_delta)
        err_lin = _huber_from_sq(sq_lin, huber_delta)
        err_ang = _huber_from_sq(sq_ang, huber_delta)
    else:
        raise ValueError(f"unknown loss_mode: {loss_mode}")
    n_valid = m.sum(dim=(2, 3)).squeeze(1).clamp_min(1.0)      # [B]
    for name, err, wt in (("pos", err_pos, w["pos"]), ("rot", err_rot, w["rot"]),
                          ("lin", err_lin, w["lin"]), ("ang", err_ang, w["ang"])):
        e = (err * m).sum(dim=(-1, -2)) / n_valid[:, None]      # [B,H]
        val = (e * denom).sum() / (b * h)
        terms[name] = val
        total = total + wt * val
    return total, {k: float(v.detach()) for k, v in terms.items()}


def contact_loss(pred, target, mask, pos_weight: float = 10.0):
    if "contact_logit" not in pred:
        return torch.zeros((), device=mask.device), 0.0
    pw = torch.tensor(pos_weight, device=mask.device)
    n = pred["contact_logit"].shape[-1]
    valid = (mask[:, None, :] & mask[:, :, None]).unsqueeze(1)
    bce = F.binary_cross_entropy_with_logits(
        pred["contact_logit"], target.float(), reduction="none", pos_weight=pw)
    num = (bce * valid).sum()
    den = valid.sum() * pred["contact_logit"].shape[1]     # per-step mean, not per-batch sum
    val = num / torch.clamp(den, min=1.0)
    return val, float(val.detach())


def bias_loss(pred, target, mask, sigma):
    """Penalise the *mean* velocity error over a rollout.

    Free-rollout error grows faster than sqrt(t), which is the signature of a
    systematic bias rather than independent noise: a constant dv error eps
    integrates into eps*t in velocity. Averaging the residual isolates it.
    """
    sc = channel_scale(sigma, pred["pos"].device)
    m = mask[:, None, :, None].float()
    w = m.sum(dim=1).clamp_min(1.0)
    total = 0.0
    for key, scale in (("linvel", sc["lin"]), ("angvel", sc["ang"])):
        err = (pred[key] - target[key]) * m
        bias = err.sum(dim=1) / w                       # [B,N,3]
        total = total + (bias.pow(2).sum(-1) / scale ** 2 * mask).sum() / mask.sum().clamp_min(1.0)
    return total


def penetration_loss(pred, static, mask, half_scale=schema.HALF_SCALE):
    half = static[..., schema.S_HALF] * half_scale                  # [B,N,3]
    hz = half[..., 2]
    bottom = pred["pos"][..., 2] - hz[:, None, :]
    is_dyn = (static[..., schema.S_TYPE.start] > 0.5).float()
    pen = F.relu(-bottom) * mask[:, None, :] * is_dyn[:, None, :]
    return (pen ** 2).mean(), float(pen.abs().max().detach())
