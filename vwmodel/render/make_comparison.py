"""Export a prediction/ground-truth pair for the Blender comparison video."""
from __future__ import annotations

import argparse

import numpy as np

from vwmodel.data.dataset import ShardDataset, collate
from vwmodel.eval.report import load_model


def build_comparison(ckpt: str, root: str = "data/shards_big", episode: int = 0,
                     horizon: int = 60, out: str = "out/pred_vs_gt.npz",
                     device: str = "cuda", stride: int = 1) -> str:
    """horizon is in model steps; stride>1 means each rendered frame is stride physics frames."""
    import torch

    model = load_model(ckpt, device)
    ds = ShardDataset(root, window=horizon, split="val", stride=stride)
    s = ds.sample(episode, horizon, stride)
    batch = {k: torch.from_numpy(v[None]).to(device) for k, v in s.items()}
    with torch.no_grad():
        pred = model.rollout(batch, horizon, teacher_prob=0.0)
    gt_pos = batch["pos"][:, 1:horizon + 1].cpu().numpy()
    gt_quat = batch["quat"][:, 1:horizon + 1].cpu().numpy()
    pr_pos = pred["pos"].cpu().numpy()
    pr_quat = pred["quat"].cpu().numpy()
    # prepend the observed first frame so both videos start from the same state
    p0 = batch["pos"][:, :1].cpu().numpy()
    q0 = batch["quat"][:, :1].cpu().numpy()
    gt_pos = np.concatenate([p0, gt_pos], axis=1)
    gt_quat = np.concatenate([q0, gt_quat], axis=1)
    pr_pos = np.concatenate([p0, pr_pos], axis=1)
    pr_quat = np.concatenate([q0, pr_quat], axis=1)
    static = np.repeat(s["static"][None], 2, axis=0).astype(np.float32)
    np.savez(out, static=static,
             pos=np.stack([gt_pos[0], pr_pos[0]]).astype(np.float32),
             quat=np.stack([gt_quat[0], pr_quat[0]]).astype(np.float32),
             mask=np.stack([s["entity_mask"], s["entity_mask"]]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default="data/shards_big")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--out", default="out/pred_vs_gt.npz")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    print("wrote", build_comparison(a.ckpt, a.root, a.episode, a.horizon, a.out, a.device))


if __name__ == "__main__":
    main()
