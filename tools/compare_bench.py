"""Paired episode bootstrap for two core_bench result files.

Usage:
    python tools/compare_bench.py BASE.json CAND.json [--metric h60_cm] [--n 20000]

The benchmark evaluates 72 frozen episodes at 3 paired windows.  Treating the
72 episode means as paired units is the correct uncertainty for an A/B
difference; the spread across windows is not independent scene variance.
"""
from __future__ import annotations

import argparse
import json

import numpy as np


def load_one(path):
    d = json.loads(open(path, encoding="utf-8").read())
    assert len(d) == 1, f"{path}: expected exactly one checkpoint entry"
    return next(iter(d.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("cand")
    ap.add_argument("--metric", default="h60_cm")
    ap.add_argument("--n", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    base, cand = load_one(a.base), load_one(a.cand)
    pb, pc = base.get("per_episode"), cand.get("per_episode")
    if not pb or not pc:
        raise SystemExit("both result files need per_episode; re-run core_bench")
    keys = sorted(set(pb) & set(pc))
    b = np.array([pb[k][a.metric] for k in keys], dtype=np.float64)
    c = np.array([pc[k][a.metric] for k in keys], dtype=np.float64)
    diff = c - b
    rng = np.random.default_rng(a.seed)
    boots = np.empty(a.n)
    for i in range(0, a.n, 500):
        m = min(500, a.n - i)
        idx = rng.integers(0, len(keys), size=(m, len(keys)))
        boots[i:i + m] = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    fams = sorted({pb[k]["family"] for k in keys})
    rows = []
    for fam in fams:
        bb = np.array([pb[k][a.metric] for k in keys if pb[k]["family"] == fam])
        cc = np.array([pc[k][a.metric] for k in keys if pc[k]["family"] == fam])
        rows.append((fam, len(bb), bb.mean(), cc.mean(), (cc - bb).mean(),
                     (cc.mean() / bb.mean() - 1.0) * 100.0))
    res = {
        "metric": a.metric, "n_paired": len(keys),
        "base_mean": float(b.mean()), "cand_mean": float(c.mean()),
        "diff": float(diff.mean()), "pct": float((c.mean() / b.mean() - 1) * 100),
        "ci95": [float(lo), float(hi)], "pct_ci95": [float(lo / b.mean() * 100), float(hi / b.mean() * 100)],
        "wins": int((diff < 0).sum()), "losses": int((diff > 0).sum()),
        "by_family": [
            {"family": f, "n": n, "base": round(float(x), 3), "cand": round(float(y), 3),
             "diff": round(float(d), 3), "pct": round(float(p), 1)}
            for f, n, x, y, d, p in rows
        ],
    }
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if a.out:
        open(a.out, "w", encoding="utf-8").write(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
