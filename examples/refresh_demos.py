"""Re-render the scene-family and long-horizon demos with the retrained model."""
import json
import os
import sys

import numpy as np
import torch

from vwmodel.eval.report import load_model
from vwmodel.factory.backends.mujoco_backend import MujocoBackend
from vwmodel.plan.eval_planning import _batch_from_traj, _scaled_spec
from vwmodel.render.replay import render

OUT = "out/showcase2"
STRIDE = 4
CKPT = "runs/g2/ckpt_final.pt"
BE = MujocoBackend()


def run(name, family, seed, scale, steps, caption):
    model = load_model(CKPT, "cuda")
    tr = BE.rollout([_scaled_spec(family, seed, scale)])[0]
    batch = {k: torch.from_numpy(v).cuda()
             for k, v in _batch_from_traj(tr, STRIDE, steps).items()}
    with torch.no_grad():
        pred = model.rollout(batch, steps, teacher_prob=0.0)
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
    render(npz, os.path.join(OUT, name + ".mp4"), fps=15, res=(720, 540),
           layout="overlay")
    err = float(np.linalg.norm(pr[-1] - gt[-1], axis=-1).max() * 100)
    print("  %-12s %6.2f cm" % (name, err), flush=True)
    return {"name": name, "video": os.path.join(OUT, name + ".mp4").replace("\\", "/"),
            "caption": caption, "final_error_cm": round(err, 2)}


def main():
    items = json.load(open(os.path.join(OUT, "manifest.json"), encoding="utf-8"))
    fresh = []
    fresh.append(run("long_h30", "collision", 101041, 1.0, 30, "2 秒推演"))
    for fam, seed, label in (("stack", 397, "堆叠塔"), ("scatter", 287, "多米诺"),
                             ("pile", 149, "密堆")):
        fresh.append(run("fam_" + fam, fam, seed, 1.0, 15, label))
    by_name = {i["name"]: i for i in items}
    for it in fresh:
        by_name[it["name"]] = it
    json.dump(list(by_name.values()),
              open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("updated", len(fresh), "videos")


if __name__ == "__main__":
    main()
