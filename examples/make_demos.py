"""Render the showcase demos: branch fantasy, long horizon, family montage."""
from __future__ import annotations

import json
import os

import numpy as np
import torch

from vwmodel.eval.report import load_model
from vwmodel.factory.backends.mujoco_backend import MujocoBackend
from vwmodel.plan.eval_planning import _batch_from_traj, _scaled_spec
from vwmodel.render.replay import render

OUT = "out/showcase2"
STRIDE = 4
BE = MujocoBackend()


def predict(ckpt, family, seed, scale, steps):
    model = load_model(ckpt, "cuda")
    tr = BE.rollout([_scaled_spec(family, seed, scale)])[0]
    batch = {k: torch.from_numpy(v).cuda() for k, v in _batch_from_traj(tr, STRIDE, steps).items()}
    with torch.no_grad():
        pred = model.rollout(batch, steps, teacher_prob=0.0)
    return tr, batch, pred


def save_and_render(name, tr, batch, pred, steps, caption):
    idx = np.arange(0, steps * STRIDE + 1, STRIDE)
    gt = tr.pos[idx]
    pr = np.concatenate([tr.pos[:1], pred["pos"][0].cpu().numpy()], axis=0)
    npz = os.path.join(OUT, name + ".npz")
    np.savez(npz,
             static=np.repeat(tr.static[None], 2, axis=0).astype(np.float32),
             pos=np.stack([gt, pr]).astype(np.float32),
             quat=np.stack([tr.quat[idx],
                            np.concatenate([tr.quat[:1], pred["quat"][0].cpu().numpy()])
                            ]).astype(np.float32),
             mask=np.ones((2, tr.static.shape[0]), bool))
    vid = render(npz, os.path.join(OUT, name + ".mp4"), fps=15, res=(720, 540),
                 layout="overlay")
    err = float(np.linalg.norm(pr[-1] - gt[-1], axis=-1).max() * 100)
    print("  %-22s final err %6.2f cm  %s" % (name, err, vid), flush=True)
    return {"name": name, "video": vid.replace("\\", "/"), "caption": caption,
            "final_error_cm": round(err, 2)}


def main():
    os.makedirs(OUT, exist_ok=True)
    items = []
    print("== branch fantasy ==", flush=True)
    for scale, label in ((0.2, "弱推 0.2x"), (0.5, "中推 0.5x"),
                         (1.0, "标准 1.0x"), (2.0, "猛推 2.0x")):
        tr, batch, pred = predict("runs/stage2_f/ckpt_final.pt",
                                  "collision", 100418, scale, 15)
        items.append(save_and_render("branch_%.1f" % scale, tr, batch, pred, 15, label))
    print("== long horizon ==", flush=True)
    tr, batch, pred = predict("runs/stage2_s/ckpt_final.pt", "collision", 101041, 1.0, 30)
    items.append(save_and_render("long_h30", tr, batch, pred, 30, "2 秒推演"))
    print("== family montage ==", flush=True)
    for fam, seed, label in (("stack", 397, "堆叠塔"), ("scatter", 287, "多米诺"),
                             ("pile", 149, "密堆")):
        tr, batch, pred = predict("runs/stage2_s/ckpt_final.pt", fam, seed, 1.0, 15)
        items.append(save_and_render("fam_%s" % fam, tr, batch, pred, 15, label))
    json.dump(items, open(os.path.join(OUT, "manifest.json"), "w"), indent=1,
              ensure_ascii=False)
    print("done:", len(items), "videos")


if __name__ == "__main__":
    main()
