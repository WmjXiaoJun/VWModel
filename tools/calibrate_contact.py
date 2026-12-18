"""Fit the contact-head bias on the TRAIN split (Platt scaling), then save a
calibrated copy of the checkpoint.  Fitting on train keeps val honest."""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch

from vwmodel import schema
from vwmodel.data.dataset import ShardDataset, collate
from vwmodel.eval.report import load_model
from vwmodel.factory.contact_label import contact_batch_shaped, shapes_from_static


def collect(model, ds, n_batches: int, device: str):
    """Return (logits, labels, valid) over the first few steps of each batch."""
    logits, labels, valid = [], [], []
    rng = np.random.default_rng(0)
    for _ in range(n_batches):
        picks = rng.integers(0, len(ds), size=8)
        batch = {k: v.to(device) for k, v in collate([ds.sample(int(i), 6) for i in picks]).items()}
        with torch.no_grad():
            pred = model.rollout(batch, 6, teacher_prob=0.0)
        static = batch["static"].detach().cpu().numpy()
        shape = shapes_from_static(static)
        half = static[:, :, schema.S_HALF] * schema.HALF_SCALE
        b, h, n = batch["pos"][:, 1:].shape[:3]
        gt = contact_batch_shaped(
            batch["pos"][:, 1:].cpu().numpy().reshape(b * h, n, 3),
            batch["quat"][:, 1:].cpu().numpy().reshape(b * h, n, 4),
            np.repeat(half, h, axis=0), np.repeat(shape, h, axis=0)).reshape(b, h, n, n)
        m = batch["entity_mask"].cpu().numpy()
        logit = pred["contact_logit"][:, :min(5, h)].cpu().numpy()
        g = (gt[:, :min(5, h)] > 0).astype(np.float32)
        v = np.zeros((b, n, n), bool)
        for i in range(b):
            v[i] = np.outer(m[i], m[i])
        v = np.repeat(v[:, None], logit.shape[1], axis=1)
        iu, ju = np.triu_indices(n, k=1)
        logits.append(logit[:, :, iu, ju][v[:, :, iu, ju]])
        labels.append(g[:, :, iu, ju][v[:, :, iu, ju]])
    return (np.concatenate(logits), np.concatenate(labels))


def f1_at(x, y, thr):
    p = x > thr
    tp = float((p & y).sum()); fp = float((p & ~y).sum()); fn = float((~p & y).sum())
    return 2 * tp / max(2 * tp + fp + fn, 1.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default="data/shards_v11")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-batches", type=int, default=40)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    model = load_model(a.ckpt, a.device)
    ds = ShardDataset(a.root, window=6, split="train", stride=4)
    logit, label = collect(model, ds, a.n_batches, a.device)
    y = label > 0.5
    best = (None, -1.0)
    for b in np.arange(-4.0, 4.01, 0.05):
        f = f1_at(logit + b, y, 0.0)
        if f > best[1]:
            best = (float(b), f)
    bias, f1_train = best
    print("train: %d pairs, positive rate %.3f" % (len(y), y.mean()))
    print("best bias %.2f -> train F1 %.4f (was %.4f at 0)"
          % (bias, f1_train, f1_at(logit, y, 0.0)))
    ck = torch.load(a.ckpt, map_location="cpu")
    ck["model"]["contact_bias"] = torch.tensor([bias])
    ck["cfg"]["contact_bias"] = bias
    torch.save(ck, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
