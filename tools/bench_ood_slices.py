"""Evaluate a stride-2 checkpoint on fixed v12 / class OOD probes.

    python tools/bench_ood_slices.py CKPT [--kinds v12,class] [--out-prefix runs/bench_fast_my]

Selections are deterministic (first 6 per sorted axis for v12; first 2 drop + 2
slide per sorted class).  These are small probes, not the frozen 72 benchmark.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_fast as bf

ROOT = Path(__file__).resolve().parents[1]


def load_v12(per_axis=6):
    root = ROOT / "data/shards_v12"
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    by = defaultdict(list)
    for ep in man["episodes"]:
        by[ep.get("axis")].append(ep)
    eps = [ep for ax in sorted(by) for ep in by[ax][:per_axis]]
    return _load(root, eps, lambda e: e.get("axis"))


def load_class(per_mode=2):
    root = ROOT / "data/shards_class_v1"
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    by = defaultdict(list)
    for ep in man["episodes"]:
        by[ep["class_name"]].append(ep)
    eps = []
    for cls in sorted(by):
        for mode in ("drop", "slide"):
            eps.extend([ep for ep in by[cls] if ep["mode"] == mode][:per_mode])
    return _load(root, eps, lambda e: e.get("class_name"))


def _load(root, eps, label_fn):
    data = {k: [] for k in ("pos", "quat", "linvel", "angvel", "action",
                            "static", "glob", "time_mask", "entity_mask")}
    for ep in eps:
        p = root / ("shard_%05d.npz" % int(ep["shard"]))
        for k in data:
            data[k].append(bf.read_row(str(p), k, int(ep["index"])))
    keys = [(ep["family"], int(ep["seed"])) for ep in eps]
    labels = [label_fn(ep) for ep in eps]
    return {k: np.stack(v) for k, v in data.items()}, keys, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--kinds", default="v12,class")
    ap.add_argument("--out-prefix", default="runs/bench_fast_ood")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    for kind in a.kinds.split(","):
        if kind == "v12":
            data, keys, labels = load_v12()
            out = a.out_prefix + "_v12.json"
        elif kind == "class":
            data, keys, labels = load_class()
            out = a.out_prefix + "_class.json"
        else:
            continue
        res = bf.bench(a.ckpt, data, labels, keys, horizon=60, n_windows=1,
                       device=a.device, model_stride=2, metric_stride=2)
        json.dump(res, open(out, "w"), indent=1)
        print(kind, {k: res[k] for k in ("h6_cm", "h24_cm", "h60_cm")}, "->", out)


if __name__ == "__main__":
    main()
