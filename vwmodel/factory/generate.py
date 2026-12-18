"""Parallel episode collection: specs -> blender -> QA -> raw npz.

    python -m vwmodel.factory.generate --n 5000 --workers 8 --out data/raw
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from vwmodel.factory import scenes


def _collect_chunk(job):
    fams, seeds, out_dir, batch = job
    from vwmodel.factory import qa
    from vwmodel.factory.backends.mujoco_backend import MujocoBackend

    be = MujocoBackend()
    specs = [scenes.make_scene(f, s) for f, s in zip(fams, seeds)]
    trajs = be.rollout(specs)
    saved, rejects, stats = 0, [], []
    for spec, traj in zip(specs, trajs):
        res = qa.check(traj)
        stats.append(res.stats)
        if not res.ok:
            rejects.append({"family": spec.family, "seed": spec.seed, "reasons": res.reasons})
            continue
        path = Path(out_dir) / f"ep_{spec.family}_{spec.seed:08d}.npz"
        np.savez(
            path,
            static=traj.static, pos=traj.pos, quat=traj.quat,
            linvel=traj.linvel, angvel=traj.angvel, action=traj.action,
            glob=traj.glob, mask=traj.mask,
            meta_json=np.array(json.dumps(traj.meta)),
        )
        saved += 1
    return {"saved": saved, "rejects": rejects, "stats": stats, "fams": fams}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="data/raw")
    ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--families", default="all")
    ap.add_argument("--weights", default="")
    args = ap.parse_args(argv)

    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.families == "all":
        weights = dict(scenes.DEFAULT_WEIGHTS)
    elif args.weights:
        weights = json.loads(args.weights)
    else:
        fams = args.families.split(",")
        weights = {f: 1.0 / len(fams) for f in fams}

    rng = np.random.default_rng(args.seed0 + 12345)
    fam_list = list(weights)
    p = np.array([weights[f] for f in fam_list], np.float64)
    p = p / p.sum()
    chosen = rng.choice(fam_list, size=args.n, p=p)
    seeds = args.seed0 + np.arange(args.n)

    jobs, cur_f, cur_s = [], [], []
    for f, s in zip(chosen, seeds):
        cur_f.append(str(f))
        cur_s.append(int(s))
        if len(cur_f) >= args.chunk:
            jobs.append((cur_f, cur_s, args.out, args.batch))
            cur_f, cur_s = [], []
    if cur_f:
        jobs.append((cur_f, cur_s, args.out, args.batch))

    t0 = time.time()
    saved_total, rejects, stats_rows = 0, [], []
    per_family = defaultdict(lambda: {"n": 0, "rejected": 0})
    # Threads (not processes): the heavy work is a blender subprocess, and the
    # DSH file sandbox forbids the named pipes multiprocessing needs on Windows.
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        for i, res in enumerate(ex.map(_collect_chunk, jobs)):
            saved_total += res["saved"]
            rejects.extend(res["rejects"])
            stats_rows.extend(res["stats"])
            for fam in res["fams"]:
                per_family[fam]["n"] += 1
            print("[%d/%d] saved=%d rejected=%d elapsed=%.1fs"
                  % (i + 1, len(jobs), saved_total, len(rejects), time.time() - t0), flush=True)

    for r in rejects:
        per_family[r["family"]]["rejected"] += 1

    report = {
        "n_requested": args.n,
        "n_saved": saved_total,
        "n_rejected": len(rejects),
        "elapsed_s": round(time.time() - t0, 1),
        "per_family": {k: dict(v) for k, v in per_family.items()},
        "rejects": rejects[:300],
        "stats": {
            "vmax_mean": float(np.mean([s["vmax"] for s in stats_rows])) if stats_rows else 0.0,
            "penetration_max": float(np.max([s["penetration"] for s in stats_rows])) if stats_rows else 0.0,
            "displacement_mean": float(np.mean([s["displacement"] for s in stats_rows])) if stats_rows else 0.0,
        },
    }
    Path(args.out, "generate_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("n_saved", "n_rejected", "elapsed_s", "per_family")}, indent=1))
    return report


if __name__ == "__main__":
    main()
