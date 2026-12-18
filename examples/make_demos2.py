"""Demos for every capability, with filmstrips that render inline in chat."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from vwmodel.eval.report import load_model
from vwmodel.factory.backends.mujoco_backend import MujocoBackend
from vwmodel.factory import scenes
from vwmodel.plan.eval_planning import _batch_from_traj, _scaled_spec
from vwmodel.render.replay import render
from vwmodel import schema

OUT = Path("out/showcase2")
STRIP = Path("out/strips")
STRIDE = 4
BE = MujocoBackend()
CKPT = "runs/loop/20261115-203749_c0/ckpt_final.pt"


def parts_of(spec):
    n = len(spec.entities)
    out = np.full((n, 4, 7), -1.0, np.float32)
    names = list(schema.SHAPES)
    for i, e in enumerate(spec.entities):
        for k, (s, h, o) in list(enumerate(getattr(e, "parts", []) or []))[:4]:
            out[i, k, 0] = names.index(s)
            out[i, k, 1:4] = h
            out[i, k, 4:7] = o
    return out


def make(name, spec, model, steps, caption, with_parts=False):
    tr = BE.rollout([spec])[0]
    batch = {k: torch.from_numpy(v).cuda()
             for k, v in _batch_from_traj(tr, STRIDE, steps).items()}
    with torch.no_grad():
        pred = model.rollout(batch, steps, teacher_prob=0.0)
    idx = np.arange(0, steps * STRIDE + 1, STRIDE)
    gt = tr.pos[idx]
    pr = np.concatenate([tr.pos[:1], pred["pos"][0].cpu().numpy()], axis=0)
    npz = OUT / (name + ".npz")
    np.savez(npz,
             static=np.repeat(tr.static[None], 2, axis=0).astype(np.float32),
             pos=np.stack([gt, pr]).astype(np.float32),
             quat=np.stack([tr.quat[idx],
                            np.concatenate([tr.quat[:1], pred["quat"][0].cpu().numpy()])
                            ]).astype(np.float32),
             mask=np.ones((2, tr.static.shape[0]), bool))
    mp4 = OUT / (name + ".mp4")
    render(str(npz), str(mp4), fps=15, res=(720, 540), layout="overlay",
           parts=parts_of(spec) if with_parts else None)
    err = float(np.linalg.norm(pr[-1] - gt[-1], axis=-1).max() * 100)
    print("  %-18s err %7.2f cm" % (name, err), flush=True)
    filmstrip(mp4, name)
    return {"name": name, "video": str(mp4).replace("\\", "/"),
            "caption": caption, "final_error_cm": round(err, 2)}


def filmstrip(mp4: Path, name: str, n: int = 4) -> None:
    import imageio_ffmpeg
    gen = imageio_ffmpeg.read_frames(str(mp4))
    meta = next(gen)
    w, h = meta["size"]
    frames = [Image.frombytes("RGB", (w, h), b) for b in gen]
    if not frames:
        return
    picks = [frames[int(k * (len(frames) - 1) / (n - 1))] for k in range(n)]
    strip = Image.new("RGB", (w * n, h))
    for i, im in enumerate(picks):
        strip.paste(im, (i * w, 0))
    STRIP.mkdir(parents=True, exist_ok=True)
    strip.save(STRIP / (name + ".png"))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    model = load_model(CKPT, "cuda")
    items = []
    print("== 分支 ==", flush=True)
    for scale, label in ((0.2, "0.2x"), (0.5, "0.5x"), (1.0, "1.0x"),
                         (2.0, "2.0x"), (3.0, "3.0x")):
        spec = _scaled_spec("collision", 100418, scale)
        items.append(make("branch_" + str(scale), spec, model, 15, "推力 " + label))
    print("== 长时推演 ==", flush=True)
    items.append(make("long_h30", _scaled_spec("collision", 101041, 1.0), model, 30, "2 秒推演"))
    print("== 场景族 ==", flush=True)
    for fam, seed, label in (("stack", 397, "堆叠塔"), ("scatter", 287, "多米诺"),
                             ("pile", 149, "密堆"), ("domino", 512, "骨牌"),
                             ("billiards", 733, "台球")):
        items.append(make("fam_" + fam, scenes.make_scene(fam, seed), model, 15, label))
    print("== 家具（带腿） ==", flush=True)
    spec = scenes.make_scene("furniture", 2)
    items.append(make("furniture", spec, model, 18, "带腿桌子", with_parts=True))
    print("== 四种形状 ==", flush=True)
    spec = scenes.make_scene("collision", 7)
    names = ["capsule", "cylinder", "sphere", "box"]
    dyn = [e for e in spec.entities if e.etype == "dynamic"]
    for i, e in enumerate(dyn):
        e.shape = names[i % 4]
        if e.shape in ("capsule", "cylinder"):
            e.half = (0.1, 0.1, 0.22)
    items.append(make("shapes4", spec, model, 15, "四种形状"))
    json.dump(items, open(OUT / "manifest2.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("done:", len(items), "demos")


if __name__ == "__main__":
    main()
