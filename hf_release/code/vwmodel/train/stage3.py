"""Stage 3: counterfactual fine-tuning on matched pairs (design doc 8).

A pair is two episodes with identical initial state and actions where exactly one
physical parameter differs.  Two extra losses make the model react to the
parameter instead of memorising trajectories:

* L_cf   : the *difference* between the two predicted futures must match the
           difference between the two ground-truth futures.
* L_mono : monotone ordering of a scalar outcome (displacement) w.r.t. the
           parameter change (heavier / more friction -> less displacement).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from vwmodel.data.dataset import ShardDataset, collate

SIGN = {"mass_up": -1, "mass_down": +1, "friction_up": -1, "friction_down": +1,
        "gravity_zero": -1, "gravity_up": +1}


def variant_sign(ref_variant: str, cf_variant: str) -> float:
    """Expected direction of the displacement change.

    +1 means the counterfactual branch should travel *further* than the reference.
    Action variants ("a0.30", "a2.50") are ordered by their force multiplier.
    """
    if ref_variant.startswith("a") and cf_variant.startswith("a"):
        try:
            k0, k1 = float(ref_variant[1:]), float(cf_variant[1:])
        except ValueError:
            return 0.0
        return 1.0 if k1 > k0 else (-1.0 if k1 < k0 else 0.0)
    return float(SIGN.get(cf_variant, 0.0))


def pair_index(ds: ShardDataset):
    """Group validation/train episodes by pair_id (from the manifest meta)."""
    groups: dict[str, list[int]] = {}
    for i, ep in enumerate(ds._episodes):
        pid = ep.get("pair_id") or ""
        if pid:
            groups.setdefault(pid, []).append(i)
    out = []
    for pid, ids in groups.items():
        if len(ids) < 2:
            continue
        ep_ids = sorted(ids, key=lambda k: 0 if ds._episodes[k].get("variant") == "ref" else 1)
        out.append(ep_ids)
    return out


def train_pairs(root: str, root_pairs: str, out_dir: str, steps: int = 400, batch_size: int = 8,
                window: int = 12, lr: float = 1e-4, cf_weight: float = 0.2,
                mono_weight: float = 0.1, margin: float = 0.02, init: str = "",
                device: str | None = None, seed: int = 0, log_every: int = 20):
    import torch

    from vwmodel.models.world_model import WorldModel
    from vwmodel.train.engine import evaluate
    from vwmodel.train.losses import dynamics_loss

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 7)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ds = ShardDataset(root_pairs, window=window, split="full")
    groups = [g for g in pair_index(ds) if len(g) >= 2]
    if not groups:
        raise RuntimeError("no counterfactual pairs found in the manifest")
    model = WorldModel().to(device)
    if init:
        ck = torch.load(init, map_location=device)
        model.load_state_dict(ck["model"])
        print("initialised from", init, flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sigma = torch.tensor(ds.sigma, dtype=torch.float32)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for step in range(1, steps + 1):
        model.train()
        picks = [groups[int(i)] for i in rng.integers(0, len(groups), size=batch_size)]
        ref_ids = [g[0] for g in picks]
        cf_ids = [g[int(1 + rng.integers(0, len(g) - 1))] for g in picks]
        ref = {k: v.to(device) for k, v in collate([ds.sample(i, window) for i in ref_ids]).items()}
        cf = {k: v.to(device) for k, v in collate([ds.sample(i, window) for i in cf_ids]).items()}
        p_ref = model.forward_window(ref)
        p_cf = model.forward_window(cf)
        t_ref = {k: ref[k][:, 1:] for k in ("pos", "quat", "linvel", "angvel")}
        t_cf = {k: cf[k][:, 1:] for k in ("pos", "quat", "linvel", "angvel")}
        l_ref, _ = dynamics_loss({k: v[:, :-1] for k, v in p_ref.items()},
                                 t_ref, ref["entity_mask"], sigma)
        l_cf_std, _ = dynamics_loss({k: v[:, :-1] for k, v in p_cf.items()},
                                    t_cf, cf["entity_mask"], sigma)
        d_pred = {k: (p_ref[k][:, :-1] - p_cf[k][:, :-1]) for k in ("pos", "quat", "linvel", "angvel")}
        d_true = {k: (t_ref[k] - t_cf[k]) for k in ("pos", "quat", "linvel", "angvel")}
        l_cf, _ = dynamics_loss(d_pred, d_true, ref["entity_mask"], sigma)
        disp_ref = (p_ref["pos"][:, -1] - ref["pos"][:, 0]).norm(dim=-1)
        disp_cf = (p_cf["pos"][:, -1] - cf["pos"][:, 0]).norm(dim=-1)
        sign = torch.tensor([variant_sign(ds._episodes[ri].get("variant", ""),
                                          ds._episodes[ci].get("variant", ""))
                             for ri, ci in zip(ref_ids, cf_ids)],
                            dtype=torch.float32, device=device)
        if mono_weight > 0:
            viol = torch.clamp(margin - sign[:, None] * (disp_ref - disp_cf), min=0.0)
            m = ref["entity_mask"].float()
            l_mono = (viol * m).sum() / m.sum().clamp_min(1.0)
        else:
            l_mono = torch.zeros((), device=device)
        loss = l_ref + 0.5 * l_cf_std + cf_weight * l_cf + mono_weight * l_mono
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % log_every == 0:
            print("[%4d] loss=%.4f ref=%.4f cf_std=%.4f cf=%.4f mono=%.4f (%.0fs)" % (
                step, float(loss.detach()), float(l_ref.detach()), float(l_cf_std.detach()),
                float(l_cf.detach()), float(l_mono.detach()), time.time() - t0), flush=True)
    torch.save({"model": model.state_dict(), "cfg": dict(window=window)},
               out / "ckpt_final.pt")
    return model


def main(argv=None):
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/shards")
    ap.add_argument("--root-pairs", default="data/shards_pairs")
    ap.add_argument("--out", default="runs/stage3")
    ap.add_argument("--init", default="runs/stage2/ckpt_final.pt")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--window", type=int, default=12)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--device", default=None)
    a = ap.parse_args(argv)
    train_pairs(a.root, a.root_pairs, a.out, steps=a.steps, batch_size=a.batch_size,
                window=a.window, lr=a.lr, init=a.init, device=a.device)


if __name__ == "__main__":
    main()
