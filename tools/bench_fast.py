"""Fast frozen benchmark without loading the 15 GB shard corpus.

This reads only the 72 frozen episodes straight out of the .npz members (row
slicing), so it takes ~5 s and <1 GB RAM instead of materialising all 185
shards.  It reports the same MPJPE definition as ``vwmodel.eval.core_bench``.

    python tools/bench_fast.py CKPT [CKPT ...] --out runs/bench_fast.json

For each horizon h it evaluates 3 evenly spaced windows (start / middle / end)
of every frozen episode, matching core_bench's n_windows=3 protocol.  Output
contains pooled cm values, by-family values and per-episode values so a paired
bootstrap can compare two checkpoints on identical (episode, window) pairs.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import numpy as np
import numpy.lib.format as fmt
import torch

from vwmodel import schema
from vwmodel.eval.metrics import mpjpe_m
from vwmodel.eval.report import load_model

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "runs/core_bench_frozen.json"
ARRAYS = ("pos", "quat", "linvel", "angvel", "action", "glob", "static",
          "entity_mask", "time_mask")
MARKS = (6, 24, 60, 120)


def _header(f):
    ver = fmt.read_magic(f)
    if ver == (1, 0):
        shape, fortran, dtype = fmt.read_array_header_1_0(f)
    elif ver == (2, 0):
        shape, fortran, dtype = fmt.read_array_header_2_0(f)
    else:
        shape, fortran, dtype = fmt.read_array_header_3_0(f)
    assert not fortran
    return shape, dtype


def read_row(npz_path, name, row):
    with zipfile.ZipFile(npz_path) as z:
        with z.open(name + ".npy") as f:
            shape, dtype = _header(f)
            off = f.tell()
            rb = int(np.prod(shape[1:])) * dtype.itemsize
            f.seek(off + int(row) * rb)
            buf = f.read(rb)
            return np.frombuffer(buf, dtype=dtype).reshape(shape[1:]).astype(np.float32).copy()


def load_frozen(root):
    root = Path(root)
    man = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    schema.activate(str(man.get("schema_version", "1.1")))
    keys = [tuple(k) for k in json.loads(FROZEN.read_text(encoding="utf-8"))["episodes"]]
    want = set(keys)
    by = {}
    for i, ep in enumerate(man["episodes"]):
        k = (str(ep.get("family")), int(ep.get("seed", 0)))
        if k in want:
            by[k] = ep
    missing = [k for k in keys if k not in by]
    if missing:
        raise RuntimeError("frozen episodes missing from manifest: %s" % missing[:5])
    data = {k: [] for k in ARRAYS}
    fams = []
    for fam, seed in keys:
        ep = by[(fam, seed)]
        p = root / f"shard_{int(ep['shard']):05d}.npz"
        for name in ARRAYS:
            data[name].append(read_row(p, name, int(ep["index"])))
        fams.append(fam)
    return {k: np.stack(v) for k, v in data.items()}, fams, keys


def window_starts(tlen, horizon, n_windows=3):
    max_start = max(0, int(tlen) - 1 - horizon)
    k = min(int(n_windows), max_start + 1)
    if k <= 1:
        return [0]
    return [int(round(j * max_start / (k - 1))) for j in range(k)]


def make_batch(data, idx, start, horizon):
    sl = slice(start, start + horizon + 1)
    sel = np.asarray(idx)
    def take(k):
        a = data[k][sel, sl] if k in ("pos", "quat", "linvel", "angvel", "action", "glob", "time_mask") else data[k][sel]
        return torch.from_numpy(np.ascontiguousarray(a))
    return {"pos": take("pos"), "quat": take("quat"), "linvel": take("linvel"),
            "angvel": take("angvel"), "action": take("action"), "glob": take("glob"),
            "time_mask": take("time_mask").bool(), "static": take("static"),
            "entity_mask": take("entity_mask").bool()}


def bench(ckpt, data, fams, keys, horizon=120, n_windows=3, device="cuda", bs=24):
    model = load_model(str(ckpt), device).eval()
    tlen = int(np.asarray(data["time_mask"]).sum(-1)[0])
    per = {h: [] for h in MARKS if h <= horizon}
    records = []
    starts = window_starts(tlen, horizon, n_windows)
    for w, st in enumerate(starts):
        for a in range(0, len(keys), bs):
            idx = list(range(a, min(a + bs, len(keys))))
            b = {k: v.to(device) for k, v in make_batch(data, idx, st, horizon).items()}
            with torch.no_grad():
                pred = model.rollout(b, horizon, teacher_prob=0.0)
            mask = b["entity_mask"].cpu().numpy()
            gt = b["pos"][:, 1:horizon + 1].cpu().numpy()
            pp = pred["pos"].cpu().numpy()
            for j, ep_i in enumerate(idx):
                rec = {"family": fams[ep_i], "seed": int(keys[ep_i][1]), "window": w}
                for h in MARKS:
                    if h <= horizon:
                        rec[h] = mpjpe_m(pp[j:j + 1, :h], gt[j:j + 1, :h], mask[j:j + 1])
                records.append(rec)
    res = {"n_scenes": len(keys), "n_windows": len(starts), "windows": starts,
           "per_episode": {}}
    for h in MARKS:
        if h <= horizon:
            res["h%d_cm" % h] = round(float(np.mean([r[h] for r in records])) * 100, 3)
    for fam in sorted(set(fams)):
        rows = [r for r in records if r["family"] == fam]
        res.setdefault("by_family", {})[fam] = {
            "h%d_cm" % h: round(float(np.mean([r[h] for r in rows])) * 100, 3)
            for h in MARKS if h <= horizon}
    for r in records:
        k = "%s:%s" % (r["family"], r["seed"])
        res["per_episode"].setdefault(k, []).append(r)
    res["per_episode"] = {
        k: {"family": rows[0]["family"], "seed": rows[0]["seed"],
            **{"h%d_cm" % h: round(float(np.mean([x[h] for x in rows])) * 100, 3)
               for h in MARKS if h <= horizon}}
        for k, rows in sorted(res["per_episode"].items())}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="+")
    ap.add_argument("--root", default=str(ROOT / "data/shards_v11"))
    ap.add_argument("--horizon", type=int, default=120)
    ap.add_argument("--windows", type=int, default=3)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="runs/bench_fast.json")
    a = ap.parse_args()
    data, fams, keys = load_frozen(a.root)
    rows = {}
    for ck in a.ckpt:
        rows[ck] = bench(ck, data, fams, keys, a.horizon, a.windows, a.device)
        print(ck, {k: v for k, v in rows[ck].items() if k != "per_episode"}, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
