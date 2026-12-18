"""Generate counterfactual pairs (Stage 3 data)."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from vwmodel.factory import pairs, qa


def _chunk(job):
    seeds, families, variants, out_dir, backend = job
    if backend == "mujoco":
        from vwmodel.factory.backends.mujoco_backend import MujocoBackend as B
    else:
        from vwmodel.factory.backends.blender_backend import BlenderBackend as B
    be = B()
    specs = []
    for seed, fam in zip(seeds, families):
        specs.extend(pairs.make_pair(fam, int(seed), variants))
    trajs = be.rollout(specs)
    saved, rejected = 0, 0
    for spec, tr in zip(specs, trajs):
        res = qa.check(tr)
        if not res.ok:
            rejected += 1
            continue
        path = Path(out_dir) / f"ep_pair_{spec.pair_id.replace('/', '_')}_{spec.variant}_{spec.seed:08d}.npz"
        np.savez(path, static=tr.static, pos=tr.pos, quat=tr.quat, linvel=tr.linvel,
                 angvel=tr.angvel, action=tr.action, glob=tr.glob, mask=tr.mask,
                 meta_json=np.array(json.dumps(tr.meta)))
        saved += 1
    return saved, rejected, len(specs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="number of base scenes")
    ap.add_argument("--out", default="data/raw_pairs")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=500000)
    ap.add_argument("--variants", default="mass,friction,gravity")
    ap.add_argument("--backend", default="mujoco", choices=["mujoco", "blender"])
    a = ap.parse_args(argv)
    variants = tuple(a.variants.split(","))
    fams = ["collision", "scatter", "ramp", "stack"]
    rng = np.random.default_rng(a.seed0)
    seeds = a.seed0 + np.arange(a.n)
    fams_pick = [fams[int(i) % len(fams)] for i in range(a.n)]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    groups = [(seeds[i:i + 4], fams_pick[i:i + 4], variants, a.out, a.backend)
              for i in range(0, a.n, 4)]
    saved = rejected = total = 0
    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for i, (s, r, t) in enumerate(ex.map(_chunk, groups)):
            saved += s
            rejected += r
            total += t
            if (i + 1) % 5 == 0:
                print(f"[{i + 1}/{len(groups)}] saved={saved} rejected={rejected}", flush=True)
    rep = {"n_bases": a.n, "n_specs": total, "n_saved": saved, "n_rejected": rejected,
           "variants": list(variants)}
    Path(a.out, "pairs_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
