"""Pick illustrative heldout class scenes and precompute GT/base/specialist rollouts.

Writes demo/demo_data.json for the static ENTIA dashboard.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bench_fast as bf
import bench_ood_slices as bos
from vwmodel import schema
from vwmodel.eval.report import load_model

DEMOS = [
    ("glass_cup_small:300000551", "玻璃杯 small · 塑料桌面滑动", "top"),
    ("book:300000946", "书 · 玻璃桌面滑动", "top"),
    ("glass_cup_large:300000818", "玻璃杯 large · 金属桌面低落", "side"),
    ("basketball:300000000", "篮球 · 木地板落球（路由回 base）", "side"),
]

CKPTS = {
    "base": "runs/loop/best_v12/ckpt_final.pt",
    "specialist": "runs/class_stageB/ckpt_final.pt",
    "lora": "runs/class_lora_s1/ckpt_merged.pt",
}


def main():
    schema.activate("1.1")
    data, keys, labels = bos.load_class(per_mode=8, heldout=True)
    # per-episode h60 numbers from the eval json
    ev = {}
    for name in ("bestv12", "class_stageB", "class_lora_s1"):
        pass
    meta = json.loads((ROOT / "data/shards_class_v1/manifest.json").read_text(encoding="utf-8"))
    meta_by = {(e.get("class_name"), int(e["seed"])): e for e in meta["episodes"]}
    by_key = {("%s:%d" % (labels[i], keys[i][1])): i for i in range(len(keys))}
    dev = "cuda"
    models = {k: load_model(str(ROOT / v), dev).eval() for k, v in CKPTS.items()}
    out = []
    for key, title, view in DEMOS:
        i = by_key[key]
        cls, seed = key.split(":")
        ep = meta_by[(cls, int(seed))]
        b = bf.make_batch(data, [i], 0, 60, model_stride=2)
        b = {k: v.to(dev) for k, v in b.items()}
        gt = b["pos"][0].cpu().numpy()  # [31,N,3] physical frames 0,2,..,60
        emask = b["entity_mask"][0].cpu().numpy().astype(bool)
        static = b["static"][0].cpu().numpy()
        n = int(emask.sum())
        ents = []
        for j in range(n):
            st = static[j]
            ents.append({
                "half": [round(float(x), 4) for x in (st[schema.S_HALF] * schema.HALF_SCALE)],
                "shape": schema.SHAPES[int(np.argmax(st[schema.S_SHAPE]))],
                "type": "static" if st[schema.S_TYPE.start + 1] > 0.5 else "dynamic",
            })
        pred = {}
        for name, m in models.items():
            with torch.no_grad():
                p = m.rollout(b, 30, teacher_prob=0.0)["pos"].cpu().numpy()[0]
            pred[name] = np.concatenate([gt[:1], p], axis=0)
        # h60 in the same definition as bench_fast (all masked entities, cm)
        h60 = {}
        for name, p in pred.items():
            h60[name] = round(float(bf.mpjpe_m(p[None, 1:], gt[None, 1:],
                                               emask[None, :]) * 100.0), 2)
        out.append({
            "key": key, "title": title, "view": view, "class_name": cls,
            "mode": ep.get("mode"), "surface": ep.get("surface_name"),
            "drop_height": ep.get("drop_height", 0), "seed": int(seed),
            "entities": ents,
            "gt": np.round(gt[:, :n], 4).tolist(),
            "pred": {k: np.round(v[:, :n], 4).tolist() for k, v in pred.items()},
            "h60": h60,
        })
        print(key, "N", n, "h60", h60, flush=True)
    (ROOT / "demo").mkdir(exist_ok=True)
    (ROOT / "demo/demo_data.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    print("wrote demo/demo_data.json")


if __name__ == "__main__":
    main()
