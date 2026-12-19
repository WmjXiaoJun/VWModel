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


def metric_indices(h, model_stride, metric_stride):
    """Indices into the predicted-step axis for physical frames m,2m,...,h."""
    if h % metric_stride:
        raise ValueError("horizon %d not divisible by metric_stride %d" % (h, metric_stride))
    if metric_stride % model_stride:
        raise ValueError("metric_stride must be a multiple of model_stride")
    return [m // model_stride - 1 for m in range(metric_stride, h + 1, metric_stride)]


def make_batch(data, idx, start, horizon, model_stride=1):
    """Slice a physical-frame window; a stride-s model sees every s-th frame."""
    frames = np.arange(start, start + horizon + 1, model_stride)
    sel = np.asarray(idx)
    def take(k):
        if k in ("static", "entity_mask"):
            a = data[k][sel]
        else:
            a = data[k][sel][:, frames]
        if k == "glob":
            a = a.copy()
            a[..., schema.G_DT] = a[..., schema.G_DT] * model_stride
        return torch.from_numpy(np.ascontiguousarray(a))
    return {"pos": take("pos"), "quat": take("quat"), "linvel": take("linvel"),
            "angvel": take("angvel"), "action": take("action"), "glob": take("glob"),
            "time_mask": take("time_mask").bool(), "static": take("static"),
            "entity_mask": take("entity_mask").bool()}


def bench(ckpt, data, fams, keys, horizon=120, n_windows=3, device="cuda",
          bs=24, model_stride=1, metric_stride=1, clip_floor=False):
    """Free-rollout MPJPE on a fixed physical-frame grid.

    model_stride : physical frames advanced per model call (1 or 2; must divide
                   every reported horizon).
    metric_stride: physical frame spacing used for scoring.  For an A/B of a
                   stride-2 model against the stride-1 baseline, pass
                   metric_stride=2 to BOTH: baseline is then scored on frames
                   2,4,...,h (identical to the stride-2 model's predictions).
    """
    if horizon % model_stride:
        raise ValueError("horizon must be divisible by model_stride")
    if metric_stride % model_stride:
        raise ValueError("metric_stride must be a multiple of model_stride")
    ck_cfg = torch.load(str(ckpt), map_location="cpu", weights_only=False).get("cfg", {})
    ck_stride = int(ck_cfg.get("stride", 1))
    if ck_stride != int(model_stride):
        raise ValueError("checkpoint cfg.stride=%s but --model-stride=%s"
                         % (ck_stride, model_stride))
    model = load_model(str(ckpt), device).eval()
    tlen = int(np.asarray(data["time_mask"]).sum(-1)[0])
    records = []
    starts = window_starts(tlen, horizon, n_windows)
    steps = horizon // model_stride
    for w, st in enumerate(starts):
        for a in range(0, len(keys), bs):
            idx = list(range(a, min(a + bs, len(keys))))
            b = {k: v.to(device) for k, v in
                 make_batch(data, idx, st, horizon, model_stride).items()}
            with torch.no_grad():
                pred = model.rollout(b, steps, teacher_prob=0.0, clip_floor=clip_floor)
            mask = b["entity_mask"].cpu().numpy()
            gt = b["pos"][:, 1:].cpu().numpy()
            pp = pred["pos"].cpu().numpy()
            for j, ep_i in enumerate(idx):
                rec = {"family": fams[ep_i], "seed": int(keys[ep_i][1]), "window": w}
                for h in MARKS:
                    if h <= horizon:
                        # physical frames metric_stride, 2*metric_stride, ..., h
                        pick = metric_indices(h, model_stride, metric_stride)
                        rec[h] = mpjpe_m(pp[j:j + 1, pick], gt[j:j + 1, pick],
                                         mask[j:j + 1])
                records.append(rec)
    res = {"n_scenes": len(keys), "n_windows": len(starts), "windows": starts,
           "horizon": horizon, "model_stride": model_stride,
           "metric_stride": metric_stride,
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
    ap.add_argument("--model-stride", type=int, default=1,
                    help="physical frames per model call (stride-2 model=2)")
    ap.add_argument("--metric-stride", type=int, default=1,
                    help="score on frames m, 2m, ...; use 2 for both sides of a stride-2 A/B")
    ap.add_argument("--clip-floor", action="store_true",
                    help="inference-only z floor projection (diagnostic ablation)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="runs/bench_fast.json")
    a = ap.parse_args()
    data, fams, keys = load_frozen(a.root)
    rows = {}
    for ck in a.ckpt:
        rows[ck] = bench(ck, data, fams, keys, a.horizon, a.windows, a.device,
                         model_stride=a.model_stride,
                         metric_stride=a.metric_stride,
                         clip_floor=a.clip_floor)
        print(ck, {k: v for k, v in rows[ck].items() if k != "per_episode"}, flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
