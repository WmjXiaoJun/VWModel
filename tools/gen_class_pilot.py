"""Generate a small class-conditioned MuJoCo pilot from physics_priors.json.

    python tools/gen_class_pilot.py --out data/raw_class_v1 --per-combo 20
    python tools/gen_class_pilot.py --limit 64 --out data/raw_class_smoke

Seeds start at 300,000,000 (v11 <=88M, v12 ~200M); no overlap.
Object class and surface material are stored in meta_json / manifest (sidecar).
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from vwmodel import schema
from vwmodel.factory import class_scenes, qa, scenes


def _collect_chunk(job):
    from vwmodel.factory.backends.mujoco_backend import MujocoBackend

    items, out_dir = job
    be = MujocoBackend()
    specs, infos = [], []
    for cls, surf, mode, seed in items:
        sp, info = class_scenes.build_class_scene(cls, surf, mode, seed)
        specs.append(sp); infos.append(info)
    trajs = be.rollout(specs)
    saved, rejected, stats = 0, [], []
    for sp, tr, info in zip(specs, trajs, infos):
        r = qa.check(tr)
        stats.append(r.stats)
        if not r.ok:
            rejected.append({"family": sp.family, "seed": sp.seed, "class": info["class_name"],
                             "surface": info["surface_name"], "mode": info["mode"],
                             "reasons": r.reasons})
            continue
        tr.meta.update(info)
        path = out_dir + "/ep_%s_%08d.npz" % (sp.family, sp.seed)
        np.savez(path, static=tr.static, pos=tr.pos, quat=tr.quat,
                 linvel=tr.linvel, angvel=tr.angvel, action=tr.action,
                 glob=tr.glob, mask=tr.mask,
                 meta_json=np.array(json.dumps(tr.meta)))
        saved += 1
    return {"saved": saved, "rejected": rejected, "stats": stats}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw_class_v1")
    ap.add_argument("--seed0", type=int, default=300000000)
    ap.add_argument("--per-combo", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--report", default="")
    a = ap.parse_args(argv)

    schedule = class_scenes.default_schedule()
    jobs = []
    seed = a.seed0
    for cls, surfaces in schedule.items():
        for surf in surfaces:
            for mode in ("drop", "slide"):
                for _ in range(a.per_combo):
                    jobs.append((cls, surf, mode, seed)); seed += 1
    if a.limit:
        jobs = jobs[:a.limit]
    out = a.out.rstrip("/\\")
    import os
    if os.path.exists(out) and any(x.startswith("ep_") for x in os.listdir(out)):
        raise SystemExit("refusing to overwrite existing episodes in " + out)
    os.makedirs(out, exist_ok=True)

    chunks = []
    for i in range(0, len(jobs), 24):
        chunks.append((jobs[i:i + 24], out))
    t0 = time.time()
    by = defaultdict(lambda: {"requested": 0, "saved": 0, "rejected": 0})
    for cls, surf, mode, _ in jobs:
        by[(cls, mode)]["requested"] += 1
    all_stats, all_rej = [], []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for n, res in enumerate(ex.map(_collect_chunk, chunks), 1):
            all_stats.extend(res["stats"]); all_rej.extend(res["rejected"])
            if n % 10 == 0 or n == len(chunks):
                print("[%d/%d] saved=%d rejected=%d elapsed=%.1fs"
                      % (n, len(chunks), len(all_stats) + len(all_rej), len(all_rej),
                         time.time() - t0), flush=True)

    for r in all_rej:
        by[(r["class"], r["mode"])]["rejected"] += 1
    # saved by (class, mode) from files' manifest-less meta is slower; derive from stats count
    # by matching requested minus rejection minus? We can count each chunk saved via meta.
    # Recompute from all saved files:
    import glob
    for f in glob.glob(out + "/ep_*.npz"):
        with np.load(f) as d:
            m = json.loads(str(d["meta_json"]))
        by[(m["class_name"], m["mode"])]["saved"] += 1

    rep = {"n_requested": len(jobs), "n_saved": sum(v["saved"] for v in by.values()),
           "n_rejected": len(all_rej), "elapsed_s": round(time.time() - t0, 1),
           "per_combo": a.per_combo,
           "by_class_mode": {"%s/%s" % k: v for k, v in sorted(by.items())},
           "rejects_sample": all_rej[:200],
           "stats": {"vmax_mean": float(np.mean([s["vmax"] for s in all_stats])) if all_stats else None,
                     "penetration_max": float(np.max([s["penetration"] for s in all_stats])) if all_stats else None,
                     "displacement_mean": float(np.mean([s["displacement"] for s in all_stats])) if all_stats else None}}
    rpath = a.report or (out + "/class_pilot_report.json")
    with open(rpath, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1, ensure_ascii=False)
    print(json.dumps({k: rep[k] for k in ("n_requested", "n_saved", "n_rejected", "elapsed_s")}, ensure_ascii=False))
    for k, v in rep["by_class_mode"].items():
        print("  %-28s req=%3d saved=%3d" % (k, v["requested"], v["saved"]))
    return rep


if __name__ == "__main__":
    main()
