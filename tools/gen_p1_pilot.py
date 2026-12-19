"""P1 domain-randomised MuJoCo pilot generator (does not touch v11).

    python tools/gen_p1_pilot.py --profile smoke --out data/raw_v12_smoke --workers 4
    python tools/gen_p1_pilot.py --profile pilot --out data/raw_v12 --workers 4

Writes raw episode npz files in the same layout as ``vwmodel.factory.generate``
plus ``axis`` in meta_json, and a detailed report.  The new seed range starts at
200,000,000 (v11 used <=88M) so there is no overlap with v11.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

from vwmodel.factory import scenes, variation

ALL = tuple(f for f in scenes.BUILDERS if f != "counterfactual")
ACT = tuple(variation.ACTION_FAMILIES)
SUP = tuple(variation.SUPPORT_FAMILIES)

# Requested counts (accepted counts will be lower due to QA).  The full pilot is
# ~11.5k requests; see runs/DATA_SOURCES_2026-12-20.md §5.b for the reasoning.
SCHEDULES = {
    "smoke": [
        ("gravity_tilt15", ALL, 30), ("gravity_half", ALL, 20),
        ("gravity_double", ALL, 20), ("gravity_zero", ACT, 40),
        ("material_low_friction", ALL, 20), ("material_high_friction", ALL, 20),
        ("material_low_restitution", ALL, 20), ("material_high_restitution", ALL, 20),
        ("material_wide_mass", ALL, 20),
        ("action_3d", ACT, 40), ("action_multi", ACT, 40), ("action_scale", ACT, 40),
        ("support_extra", SUP, 40), ("density_stress", ("stress",), 30),
    ],
    "pilot": [
        ("gravity_tilt15", ALL, 1200), ("gravity_half", ALL, 500),
        ("gravity_double", ALL, 400), ("gravity_zero", ACT, 450),
        ("material_low_friction", ALL, 450), ("material_high_friction", ALL, 450),
        ("material_low_restitution", ALL, 450), ("material_high_restitution", ALL, 450),
        ("material_wide_mass", ALL, 500),
        ("action_3d", ACT, 1300), ("action_multi", ACT, 800),
        ("action_scale", ACT, 800),
        ("support_extra", SUP, 2500), ("density_stress", ("stress",), 1200),
    ],
}


def build_jobs(profile, seed0):
    sched = SCHEDULES[profile]
    rng = np.random.default_rng(seed0 + 20261220)
    jobs = []
    seed = int(seed0)
    for axis, fams, count in sched:
        for _ in range(count):
            fam = str(rng.choice(fams))
            jobs.append((axis, fam, int(seed)))
            seed += 1
    return jobs


def _collect_chunk(job):
    from vwmodel.factory import qa
    from vwmodel.factory.backends.mujoco_backend import MujocoBackend

    axis, pairs, out_dir = job
    be = MujocoBackend()
    specs, skipped = [], []
    for fam, seed in pairs:
        sp = scenes.make_scene(fam, seed)
        try:
            sp = variation.apply_variation(
                sp, axis, rng=np.random.default_rng(seed + 7919))
        except Exception as exc:
            skipped.append((fam, seed, "variation_error:" + type(exc).__name__))
            continue
        if sp is None:
            skipped.append((fam, seed, "not_applicable"))
            continue
        specs.append(sp)
    if not specs:
        return {"saved": 0, "skipped": skipped, "rejected": [], "stats": []}
    try:
        trajs = be.rollout(specs)
    except Exception as exc:
        return {"saved": 0, "skipped": skipped,
                "rejected": [{"family": sp.family, "seed": sp.seed,
                              "axis": axis, "reasons": ["exception:" + type(exc).__name__]}
                             for sp in specs],
                "stats": [], "hard_error": repr(exc)}
    saved, rejected, stats = 0, [], []
    for spec, traj in zip(specs, trajs):
        r = qa.check(traj)
        stats.append(r.stats)
        if not r.ok:
            rejected.append({"family": spec.family, "seed": spec.seed,
                             "axis": axis, "reasons": r.reasons})
            continue
        traj.meta["axis"] = axis
        path = Path(out_dir) / f"ep_{spec.family}_{spec.seed:08d}.npz"
        np.savez(path, static=traj.static, pos=traj.pos, quat=traj.quat,
                 linvel=traj.linvel, angvel=traj.angvel, action=traj.action,
                 glob=traj.glob, mask=traj.mask,
                 meta_json=np.array(json.dumps(traj.meta)))
        saved += 1
    return {"saved": saved, "skipped": skipped, "rejected": rejected,
            "stats": stats}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=("smoke", "pilot"), default="smoke")
    ap.add_argument("--out", default="data/raw_v12_smoke")
    ap.add_argument("--seed0", type=int, default=200000000)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--executor", choices=("process", "thread"), default="process",
                    help="process avoids the GIL; thread is the old fallback")
    ap.add_argument("--chunk", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="debug: cap requested jobs")
    ap.add_argument("--report", default="")
    a = ap.parse_args(argv)

    out = Path(a.out)
    if out.exists() and any(out.glob("ep_*.npz")):
        raise SystemExit(f"refusing to overwrite existing episodes in {out}; use a fresh --out")
    out.mkdir(parents=True, exist_ok=True)
    jobs = build_jobs(a.profile, a.seed0)
    if a.limit:
        jobs = jobs[:a.limit]
    chunks = []
    i = 0
    while i < len(jobs):
        axis = jobs[i][0]
        j = i
        while j < len(jobs) and jobs[j][0] == axis and j - i < a.chunk:
            j += 1
        chunks.append((axis, [(f, s) for _, f, s in jobs[i:j]], str(out)))
        i = j

    t0 = time.time()
    by_axis = defaultdict(lambda: {"requested": 0, "saved": 0, "rejected": 0,
                                   "skipped": 0, "reject_reasons": {},
                                   "families": defaultdict(int)})
    for ax, fs, _ in ((j[0], j[1], None) for j in jobs):
        by_axis[ax]["requested"] += 1
        by_axis[ax]["families"][fs] += 1
    all_stats, all_rej = [], []
    ex_cls = ProcessPoolExecutor if a.executor == "process" else ThreadPoolExecutor
    with ex_cls(max_workers=a.workers) as ex:
        for n, res in enumerate(ex.map(_collect_chunk, chunks), 1):
            # recover axis from chunk by matching full chunk list; easier: map by chunk index
            # we rely on order: recompute axis from chunk list
            axis = chunks[n - 1][0]
            rec = by_axis[axis]
            rec["saved"] += res["saved"]
            rec["skipped"] += len(res.get("skipped", []))
            rec["rejected"] += len(res.get("rejected", []))
            for rr in res.get("rejected", []):
                for reason in rr["reasons"]:
                    key = reason.split("(")[0]
                    rec["reject_reasons"][key] = rec["reject_reasons"].get(key, 0) + 1
                all_rej.append(rr)
            all_stats.extend(res.get("stats", []))
            if n % 10 == 0 or n == len(chunks):
                print("[%d/%d] saved=%d rejected=%d elapsed=%.1fs"
                      % (n, len(chunks), len(all_stats) + len(all_rej),
                         len(all_rej), time.time() - t0), flush=True)

    # summary
    rep = {"profile": a.profile, "seed0": a.seed0, "n_requested": len(jobs),
           "n_saved": sum(v["saved"] for v in by_axis.values()),
           "n_rejected": sum(v["rejected"] for v in by_axis.values()),
           "n_skipped": sum(v["skipped"] for v in by_axis.values()),
           "elapsed_s": round(time.time() - t0, 1),
           "by_axis": {}, "rejects_sample": all_rej[:300],
           "stats": {"vmax_mean": float(np.mean([s["vmax"] for s in all_stats])) if all_stats else None,
                     "penetration_max": float(np.max([s["penetration"] for s in all_stats])) if all_stats else None,
                     "displacement_mean": float(np.mean([s["displacement"] for s in all_stats])) if all_stats else None}}
    for ax, v in by_axis.items():
        rep["by_axis"][ax] = {**{k: v[k] for k in ("requested", "saved", "rejected", "skipped")},
                              "families": dict(v["families"]),
                              "reject_reasons": v["reject_reasons"],
                              "accept_rate": round(v["saved"] / max(1, v["requested"]), 3)}
    rpath = Path(a.report) if a.report else out / "generate_variation_report.json"
    rpath.parent.mkdir(parents=True, exist_ok=True)
    rpath.write_text(json.dumps(rep, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: rep[k] for k in ("profile", "n_requested", "n_saved", "n_rejected",
                                         "n_skipped", "elapsed_s")}, ensure_ascii=False))
    for ax, v in rep["by_axis"].items():
        print("  %-26s req=%4d saved=%4d rate=%.3f reject=%s" % (
            ax, v["requested"], v["saved"], v["accept_rate"], v["reject_reasons"]))
    return rep


if __name__ == "__main__":
    main()
