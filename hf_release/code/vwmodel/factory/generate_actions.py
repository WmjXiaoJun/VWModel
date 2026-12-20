"""Action-augmented collection: the same scene simulated at several force levels.

Why this exists
---------------
Measured on the first model (runs/stage2s4): with an identical initial state, a
15x change of the push force moved the ground-truth final position from 1.14 m
to 3.67 m, while the model's prediction stayed at 0.92-0.94 m.  The model had
learned "how this scene usually evolves" from the velocity at t0 and was
effectively ignoring the action channel, because every scene in the dataset had
exactly one force level.

Emitting the same scene at several force multipliers forces the action to be
informative: the only thing that differs between siblings is the force.
"""
from __future__ import annotations

import argparse
import copy
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from vwmodel.factory import qa, scenes

DEFAULT_SCALES = (0.3, 0.6, 1.0, 1.6, 2.5)


def _chunk(job):
    seeds, fams, scales, out_dir, backend = job
    if backend == "mujoco":
        from vwmodel.factory.backends.mujoco_backend import MujocoBackend as B
    else:
        from vwmodel.factory.backends.blender_backend import BlenderBackend as B
    be = B()
    specs = []
    for seed, fam in zip(seeds, fams):
        base = scenes.make_scene(fam, int(seed))
        for k in scales:
            sp = copy.deepcopy(base)
            for a in sp.actions:
                a.magnitude = float(a.magnitude * k)
            sp.family = "action_aug"
            sp.pair_id = f"{fam}-{seed}"
            sp.variant = f"a{k:.2f}"
            specs.append(sp)
    trajs = be.rollout(specs)
    saved = rejected = 0
    for spec, tr in zip(specs, trajs):
        if not qa.check(tr).ok:
            rejected += 1
            continue
        name = f"ep_aug_{spec.pair_id}_{spec.variant}_{int(spec.seed):08d}.npz"
        np.savez(Path(out_dir) / name, static=tr.static, pos=tr.pos, quat=tr.quat,
                 linvel=tr.linvel, angvel=tr.angvel, action=tr.action, glob=tr.glob,
                 mask=tr.mask, meta_json=np.array(json.dumps(tr.meta)))
        saved += 1
    return saved, rejected, len(specs)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="number of base scenes")
    ap.add_argument("--out", default="data/raw_aug")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed0", type=int, default=1200000)
    ap.add_argument("--scales", default=",".join(str(s) for s in DEFAULT_SCALES))
    ap.add_argument("--families", default="collision,scatter,stack")
    ap.add_argument("--backend", default="mujoco", choices=["mujoco", "blender"])
    a = ap.parse_args(argv)
    scales = tuple(float(s) for s in a.scales.split(","))
    fams = [f for f in a.families.split(",")]
    seeds = a.seed0 + np.arange(a.n)
    fam_pick = [fams[i % len(fams)] for i in range(a.n)]
    Path(a.out).mkdir(parents=True, exist_ok=True)
    groups = [(seeds[i:i + 4], fam_pick[i:i + 4], scales, a.out, a.backend)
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
           "scales": list(scales), "families": fams}
    Path(a.out, "action_aug_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
