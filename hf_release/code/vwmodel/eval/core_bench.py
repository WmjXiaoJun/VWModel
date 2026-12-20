"""Frozen core benchmark: the same scenes, compared across training cycles.

The original version picked each episode's time window with Python's ``hash()``.
That hash is randomised per process, so the same checkpoint scored differently
across runs (we measured 11.35 vs 12.48 cm h60 for the *same* weights).  This
version pins both the episode list and the window starts:

* the 72 episodes are the existing ``runs/core_bench_frozen.json`` list;
* for a given horizon each episode is evaluated from evenly spaced starts
  (default 3: start / middle / end of the usable range), so the score is a
  deterministic average over early, mid and late windows;
* no network access, no random state: re-running the command returns the exact
  same numbers.

A single window is still available with ``--windows 1`` (start chosen by a
stable CRC32 seed, not ``hash()``).
"""
from __future__ import annotations

import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import torch

from vwmodel.data.dataset import ShardDataset, collate
from vwmodel.eval.metrics import mpjpe_m
from vwmodel.eval.report import load_model

# families that existed before the scene expansion: a fixed test bed
CORE = ("freefall", "collision", "stack", "scatter", "ramp", "pile")
N_PER_FAMILY = 12
# episodes are 128 frames; training and the gate both advance ONE frame per
# model call (stage2 samples with stride 1), so the benchmark must do the same
MAX_STEPS = 120
STRIDE = 1
FROZEN = Path("runs/core_bench_frozen.json")
DEFAULT_ROOT = "data/shards_v11"


def _ep_key(ds, i):
    # (family, seed) only: a repack renumbers shard slots, which would silently
    # invalidate the frozen list and re-sample a new test set
    ep = ds._episodes[ds._ids[i]]
    return [str(ep.get("family")), int(ep.get("seed", 0))]


def _stable_seed(fam: str, seed: int) -> int:
    """Process-independent 32-bit seed (Python's hash() is salted per run)."""
    return zlib.crc32(f"{fam}:{seed}".encode("utf-8")) & 0xFFFFFFFF


def frozen_ids(ds):
    """The val split moves as shards grow, so pin the episodes on first use."""
    if FROZEN.exists():
        saved = json.loads(FROZEN.read_text(encoding="utf-8"))
        want = {tuple(k) for k in saved.get("episodes", [])}
        picks = [i for i in range(len(ds)) if tuple(_ep_key(ds, i)) in want]
        if len(picks) >= 60:
            return picks
        print("warning: frozen list matched only %d episodes, re-sampling" % len(picks))
    picks = []
    for fam in CORE:
        ids = [i for i in range(len(ds))
               if ds._episodes[ds._ids[i]].get("family") == fam]
        ids.sort(key=lambda i: int(ds._episodes[ds._ids[i]].get("seed", 0)))
        if len(ids) > N_PER_FAMILY:
            step = len(ids) / N_PER_FAMILY
            ids = [ids[int(k * step)] for k in range(N_PER_FAMILY)]
        picks.extend(ids)
    if not FROZEN.exists():
        FROZEN.write_text(json.dumps({"episodes": [_ep_key(ds, i) for i in picks]}),
                          encoding="utf-8")
    return picks


def _episode_len(ds, i):
    ep = ds._episodes[ds._ids[i]]
    sh = ds._shard(ep["shard"])
    return int(np.asarray(sh["time_mask"][ep["index"]]).sum())


def window_starts(ds, i, horizon, n_windows=3):
    """Deterministic frame starts for one episode and horizon.

    For n_windows > 1 use evenly spaced starts covering the usable range.  For
    n_windows == 1 use a stable CRC32-seeded random start.
    """
    tlen = _episode_len(ds, i)
    max_start = max(0, tlen - 1 - horizon)
    if n_windows <= 1:
        fam, seed = _ep_key(ds, i)
        rng = np.random.default_rng(_stable_seed(fam, seed))
        return [int(rng.integers(0, max_start + 1))]
    k = min(int(n_windows), max_start + 1)
    if k <= 1:
        return [0]
    return [int(round(j * max_start / (k - 1))) for j in range(k)]


def bench(ckpt, root=DEFAULT_ROOT, horizon=60, device="cuda", n_windows=3,
          batch_size=24, stride=1, metric_stride=1):
    """Benchmark a model on fixed physical frames.

    stride: physical frames advanced per model call (1 for ENTIA-3, 2 for a
    stride-2 fine-tune).  metric_stride lets a stride-2 model be compared with
    the stride-1 baseline on the *same* physical frame grid (e.g. frames
    2,4,...,h): pass metric_stride=2 for both.
    """
    if horizon % stride:
        raise ValueError("horizon %d must be divisible by stride %d" % (horizon, stride))
    if metric_stride % stride:
        raise ValueError("metric_stride must be a multiple of model stride")
    model = load_model(ckpt, device)
    ck_stride = int(getattr(model, "stride", 1))
    if ck_stride != int(stride):
        raise ValueError("checkpoint cfg.stride=%s but --stride=%s" % (ck_stride, stride))
    if horizon > MAX_STEPS:
        print("clamping horizon %d -> %d steps (episode length limit)"
              % (horizon, MAX_STEPS))
        horizon = MAX_STEPS
    steps = horizon // stride
    ds = ShardDataset(root, window=steps, split="val", stride=stride)
    picks = frozen_ids(ds)
    marks = sorted({6, 24, 60, min(horizon, 120)})
    marks = [h for h in marks if h <= horizon and h % stride == 0 and h % metric_stride == 0]
    per_episode = [window_starts(ds, i, horizon, n_windows) for i in picks]
    max_windows = max(len(x) for x in per_episode)

    records = []
    for w in range(max_windows):
        pairs = [(picks[j], all_starts[w])
                 for j, all_starts in enumerate(per_episode)
                 if w < len(all_starts)]
        for a in range(0, len(pairs), batch_size):
            chunk = pairs[a:a + batch_size]
            samples = [ds.sample(ep_i, steps, start=st) for ep_i, st in chunk]
            batch = {k: v.to(device) for k, v in collate(samples).items()}
            with torch.no_grad():
                pred = model.rollout(batch, steps, teacher_prob=0.0)
            mask = batch["entity_mask"].cpu().numpy()
            gt = batch["pos"][:, 1:].cpu().numpy()
            pp = pred["pos"].cpu().numpy()
            for b_i, (ep_i, _) in enumerate(chunk):
                fam, seed = _ep_key(ds, ep_i)
                row = {"family": fam, "seed": seed, "window": w}
                for h in marks:
                    pick = [m // stride - 1 for m in range(metric_stride, h + 1, metric_stride)]
                    row[h] = mpjpe_m(pp[b_i:b_i + 1, pick], gt[b_i:b_i + 1, pick],
                                     mask[b_i:b_i + 1])
                records.append(row)

    out = {}
    for h in marks:
        errs = np.asarray([r[h] for r in records], dtype=np.float64)
        out["h%d_cm" % h] = round(float(errs.mean()) * 100, 3)
        # spread across the independent window positions (diagnostic only)
        by_w = {}
        for r in records:
            by_w.setdefault(r["window"], []).append(r[h])
        if len(by_w) > 1:
            out["h%d_std_cm" % h] = round(float(np.std([np.mean(v) for v in by_w.values()])) * 100, 3)
    out["horizon"] = horizon
    out["model_stride"] = stride
    out["metric_stride"] = metric_stride
    out["n_scenes"] = len(picks)
    out["n_windows"] = len(records)
    out["windows_per_scene"] = n_windows
    out["by_family"] = {}
    for fam in sorted({r["family"] for r in records}):
        rows = [r for r in records if r["family"] == fam]
        out["by_family"][fam] = {
            "h%d_cm" % h: round(float(np.mean([r[h] for r in rows])) * 100, 3)
            for h in marks
        }
    # Per-episode averages (the three windows are paired across checkpoints).
    # A paired bootstrap over these 72 values is the right uncertainty for an
    # A/B difference; the per-window spread is not independent scenes.
    out["per_episode"] = {}
    for r in records:
        key = "%s:%s" % (r["family"], r["seed"])
        out["per_episode"].setdefault(key, []).append(r)
    out["per_episode"] = {
        key: {"family": rows[0]["family"], "seed": rows[0]["seed"],
              **{"h%d_cm" % h: round(float(np.mean([x[h] for x in rows])) * 100, 3)
                 for h in marks}}
        for key, rows in sorted(out["per_episode"].items())
    }
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="+")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--horizon", type=int, default=120)
    ap.add_argument("--windows", type=int, default=3,
                    help="evenly spaced time windows per episode (1 = stable random start)")
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--stride", type=int, default=1,
                    help="physical frames advanced per model call")
    ap.add_argument("--metric-stride", type=int, default=None,
                    help="score on frames m,2m,... (default = --stride; use 2 for baseline too)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="runs/core_bench.json")
    a = ap.parse_args()
    metric_stride = a.metric_stride if a.metric_stride is not None else a.stride
    rows = {}
    for ck in a.ckpt:
        rows[ck] = bench(ck, a.root, horizon=a.horizon, device=a.device,
                         n_windows=a.windows, batch_size=a.batch_size,
                         stride=a.stride, metric_stride=metric_stride)
        print(ck, rows[ck], flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
