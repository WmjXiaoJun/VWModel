"""Create data/shards_mix1: v11 + up-weighted v12 + up-weighted class pilot.

Hardlinks shard files (same drive) and writes a combined manifest; no tensor
copy.  v12 is repeated 3x and class_v1 4x to offset the 90k v11 majority.
The v11 stats.json is kept as the normaliser (same 13-D dyn scaling contract).

    python tools/make_mix_dataset.py --out data/shards_mix1
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = [
    ("data/shards_v11", 1),
    ("data/shards_v12", 3),
    ("data/shards_class_v1", 4),
]
PROFILES = {
    "mix1": SOURCES,
    "mixclass": [("data/shards_v11", 1), ("data/shards_class_v1", 50)],
    "mixclass20": [("data/shards_v11", 1), ("data/shards_class_v1", 20)],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/shards_mix1")
    ap.add_argument("--profile", choices=("mix1", "mixclass", "mixclass20"), default="mix1")
    a = ap.parse_args()
    sources = PROFILES[a.profile]
    out = a.out if os.path.isabs(a.out) else os.path.join(ROOT, a.out)
    if os.path.exists(out):
        raise SystemExit("refusing to overwrite " + out)
    os.makedirs(out)
    shards, eps = [], []
    for rel, rep in sources:
        root = os.path.join(ROOT, rel)
        man = json.load(open(os.path.join(root, "manifest.json"), encoding="utf-8"))
        idx_map = {}
        for i, sh in enumerate(man["shards"]):
            src = os.path.join(root, sh["file"])
            dst_name = "shard_%05d.npz" % len(shards)
            os.link(src, os.path.join(out, dst_name))
            sh = dict(sh); sh["file"] = dst_name
            idx_map[i] = len(shards)
            shards.append(sh)
        for k in range(rep):
            for ep in man["episodes"]:
                e = dict(ep); e["shard"] = idx_map[int(ep["shard"])]
                e["mix_source"] = rel.split("/")[-1]
                e["mix_copy"] = k
                eps.append(e)
        print(rel, "episodes", len(man["episodes"]), "x", rep,
              "shards", len(man["shards"]), flush=True)
    m11 = json.load(open(os.path.join(ROOT, "data/shards_v11/manifest.json"), encoding="utf-8"))
    mix = {"schema_version": "1.1", "epoch": 0, "n_episodes": len(eps),
           "n_max": 32, "shards": shards, "episodes": eps,
           "backend": "mujoco", "physics": m11.get("physics", {}),
           "mix": {"sources": sources, "normaliser": "v11 stats"}}
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(mix, fh, indent=1)
    shutil.copyfile(os.path.join(ROOT, "data/shards_v11/stats.json"),
                    os.path.join(out, "stats.json"))
    print("wrote", out, "n_episodes", len(eps), "n_shards", len(shards))


if __name__ == "__main__":
    main()
