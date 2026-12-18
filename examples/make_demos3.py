"""Demos built from real episodes: no hand-made scenes, no distribution surprises."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from vwmodel.data.dataset import ShardDataset, collate
from vwmodel.eval.report import load_model
from vwmodel.render.replay import render

OUT = Path("out/showcase2")
STRIPS = Path("out/strips")
CKPT = "runs/long_ft/ckpt_final.pt"
STRIDE = 4
BE_FAMILIES = (("stack", "堆叠塔"), ("domino", "骨牌"), ("furniture", "桌面"),
               ("stairs", "台阶"), ("shelf", "货架"), ("ledge", "悬空平台"),
               ("billiards", "台球"), ("pile", "密堆"))


def strip(mp4: Path, name: str, n: int = 4) -> None:
    import imageio_ffmpeg
    gen = imageio_ffmpeg.read_frames(str(mp4))
    meta = next(gen)
    w, h = meta["size"]
    frames = [Image.frombytes("RGB", (w, h), b) for b in gen]
    if not frames:
        return
    picks = [frames[int(k * (len(frames) - 1) / (n - 1))] for k in range(n)]
    out = Image.new("RGB", (w * n, h))
    for i, im in enumerate(picks):
        out.paste(im, (i * w, 0))
    STRIPS.mkdir(parents=True, exist_ok=True)
    out.save(STRIPS / (name + ".png"))


def demo(name, ds, idx, model, steps, caption, device="cuda"):
    s = ds.sample(idx, steps + 1, stride=STRIDE)
    batch = {k: torch.from_numpy(np.asarray(v))[None].to(device) for k, v in s.items()}
    with torch.no_grad():
        pred = model.rollout(batch, steps, teacher_prob=0.0)
    gt = np.asarray(s["pos"])[1:steps + 1][None]
    pr = pred["pos"].cpu().numpy()
    mask = np.asarray(s["entity_mask"])[None]
    err = np.where(mask, np.linalg.norm(pr - gt, axis=-1), 0)
    static = np.asarray(s["static"])[None]
    n_static = np.repeat(static, 2, axis=0)
    gt_all = np.asarray(s["pos"])[None][:, :steps + 1]
    pr_all = np.concatenate([np.asarray(s["pos"])[None][:, :1], pr], axis=1)
    quat_gt = np.asarray(s["quat"])[None][:, :steps + 1]
    quat_pr = np.concatenate([quat_gt[:, :1], pred["quat"].cpu().numpy()], axis=1)
    npz = OUT / (name + ".npz")
    np.savez(npz, static=np.stack([static[0], static[0]]).astype(np.float32),
             pos=np.stack([gt_all[0], pr_all[0]]).astype(np.float32),
             quat=np.stack([quat_gt[0], quat_pr[0]]).astype(np.float32),
             mask=np.ones((2, static.shape[1]), bool))
    mp4 = OUT / (name + ".mp4")
    render(str(npz), str(mp4), fps=15, res=(720, 540), layout="overlay")
    strip(mp4, name)
    print("  %-16s h%ds mean %6.3f cm  max %7.2f cm"
          % (name, steps * STRIDE, err.mean() * 100, err.max() * 100), flush=True)
    return {"name": name, "video": str(mp4).replace("\\", "/"), "caption": caption,
            "mean_error_cm": round(float(err.mean() * 100), 2),
            "max_error_cm": round(float(err.max() * 100), 2)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model(CKPT, "cuda")
    ds = ShardDataset("data/shards_v11", window=61, split="val", stride=4)
    fams = {}
    for i in range(len(ds)):
        ep = ds._episodes[ds._ids[i]]
        fam = ep.get("family")
        fams.setdefault(fam, []).append(i)
    items = []
    for fam, label in BE_FAMILIES:
        ids = fams.get(fam, [])
        if not ids:
            print("  skip", fam, "(no episodes)"); continue
        items.append(demo("fam_" + fam, ds, ids[len(ids) // 3], model, 15, label))
    items.append(demo("long_h30", ds, fams["collision"][len(fams["collision"]) // 2],
                      model, 30, "2 秒推演"))
    json.dump(items, open(OUT / "manifest2.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("done", len(items))


if __name__ == "__main__":
    main()
