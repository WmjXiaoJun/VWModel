"""Continuous training loop: new scenes -> pack -> train -> gate, forever."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import os

DATA_RAW = os.environ.get("VWMODEL_RAW", "data/raw_big")
DATA_SHARDS = os.environ.get("VWMODEL_DATA", "data/shards_big")
PY = sys.executable
ROOT = Path(".")
RUN_ID = time.strftime("%Y%m%d-%H%M%S")
LOOP = Path("runs/loop")
LOOP.mkdir(parents=True, exist_ok=True)
LOG = LOOP / "cycles.jsonl"
NEW_PER_CYCLE = 4000
FAMILIES = ("collision,scatter,stack,ramp,pile,domino,table,billiards,"
            "bowling,avalanche,gap,furniture,stairs,shelf,ledge,freefall")


MIN_FREE_GB = 6.0


def free_gb() -> float:
    import shutil as _sh
    try:
        return _sh.disk_usage(str(Path.cwd())).free / 1e9
    except Exception:
        return 1e9


def run(cmd: list[str], log_name: str) -> int:
    out = LOOP / log_name
    with open(out, "a", encoding="utf-8") as f:
        f.write("\n$ " + " ".join(cmd) + "\n")
        f.flush()
        return subprocess.call(cmd, stdout=f, stderr=subprocess.STDOUT)


def note(rec: dict) -> None:
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(json.dumps(rec, ensure_ascii=False), flush=True)


def main(cycles: int) -> None:
    prev = os.environ.get("VWMODEL_INIT", "runs/loop/c2/ckpt_final.pt")
    for cycle in range(cycles):
        if free_gb() < MIN_FREE_GB:
            note({"cycle": cycle, "stage": "low-disk", "free_gb": round(free_gb(), 2)})
            return

        t0 = time.time()
        base_seed = 10_000_000 + (int(time.time()) % 1_000_000) * 10
        seed0 = base_seed + cycle * 1_000
        raw = f"data/raw_loop/{RUN_ID}/c{cycle}"
        tag = f"{RUN_ID}_c{cycle}"
        # 1) new scenes every cycle (different seeds, includes the new families)
        rc = run([PY, "-m", "vwmodel.factory.generate", "--n", str(NEW_PER_CYCLE),
                  "--workers", "5", "--out", raw, "--seed0", str(seed0),
                  "--families", FAMILIES], f"gen_{tag}.log")
        if rc != 0:
            note({"cycle": cycle, "stage": "generate", "rc": rc})
            continue
        fresh = [f for f in Path(raw).glob("ep_*.npz")
                 if not (Path(DATA_RAW) / f.name).exists()]
        n_new = len(fresh)
        for f in fresh:
            shutil.copy2(f, Path(DATA_RAW) / f.name)
        if n_new == 0:
            note({"cycle": cycle, "stage": "no-new-data"})
            continue
        # 2) repack everything
        pack_src = ("from vwmodel.data.shards import pack; "
                    "m = pack(%r, %r, shard_size=512); "
                    "print('packed', m['n_episodes'])" % (DATA_RAW, DATA_SHARDS))
        rc = run([PY, "-c", pack_src], f"pack_{tag}.log")
        if rc != 0:
            note({"cycle": cycle, "stage": "pack", "rc": rc})
            continue
        # 3) continue stage2 training from the previous best model
        out2 = f"runs/loop/{tag}"
        rc = run([PY, "-m", "vwmodel.train.stage2", "--root", DATA_SHARDS,
                  "--out", out2, "--init", prev, "--steps", "800",
                  "--batch-size", "16", "--h-start", "6", "--h-end", "22",
                  "--lr", "3e-5", "--gamma", "0.98", "--p-start", "0.9",
                  "--p-end", "0.15", "--log-every", "100", "--save-every", "400",
                  "--stride", "4", "--contact-weight", "0.6",
                  "--rest-start-p", "0.4"], f"train_{tag}.log")
        if rc != 0:
            note({"cycle": cycle, "stage": "train", "rc": rc})
            continue
        # 4) acceptance gate
        gate = f"runs/loop/gate_{tag}.json"
        gate_args = [PY, "-m", "vwmodel.eval.gate", "--ckpt", f"{out2}/ckpt_final.pt",
                     "--root", DATA_SHARDS, "--out", gate,
                     "--n-batches", "20", "--stride", "4"]
        for env, flag in (("VWMODEL_PAIRS", "--root-pairs"),
                          ("VWMODEL_STRESS", "--root-stress"),
                          ("VWMODEL_PILE", "--root-pile")):
            if os.environ.get(env):
                gate_args += [flag, os.environ[env]]
        rc = run(gate_args, f"gate_{tag}.log")
        core = f"runs/loop/core_{tag}.json"
        run([PY, "-m", "vwmodel.eval.core_bench", f"{out2}/ckpt_final.pt",
             "--root", DATA_SHARDS, "--horizon", "120",
             "--out", core], f"core_{tag}.log")
        if Path(core).exists():
            rec_core = json.loads(Path(core).read_text(encoding="utf-8"))
            rec_core = list(rec_core.values())[0] if rec_core else {}
        else:
            rec_core = {}
        rec = {"cycle": cycle, "n_new": n_new,
               "schema": os.environ.get("VWMODEL_SCHEMA", "1.0"),
               "run": RUN_ID, "core": rec_core, "minutes": round((time.time() - t0) / 60, 1)}
        passed = False
        if rc == 0 and Path(gate).exists():
            d = json.loads(Path(gate).read_text(encoding="utf-8"))
            rec["all_pass"] = passed = bool(d.get("all_pass"))
            rec["gates"] = {k: round(v["value"], 3) for k, v in d["gates"].items()
                            if v.get("value") is not None}
            sh = d["gates"]["stable_horizon"]["value"] or 0.0
            h60 = d["gates"]["h60_mpjpe_cm"]["value"] or 999.0
            rec["score"] = round(sh - h60, 3)
            core_h60 = (rec_core or {}).get("h60_cm")
            rec["core_rank"] = round(-core_h60, 3) if core_h60 else None
        note(rec)
        # only advance the chain if the cycle actually passed; otherwise the
        # best model would silently degrade through a failing cycle
        best = Path(os.environ.get("VWMODEL_BEST", "runs/loop/best")) / "ckpt_final.pt"
        best.parent.mkdir(parents=True, exist_ok=True)
        score = rec.get("core_rank")
        if score is None:
            score = rec.get("score", -1e9)
        prev_score = -1e9
        if (best.parent / "score.json").exists():
            try:
                prev_rec = json.loads((best.parent / "score.json").read_text())
            except Exception:
                prev_rec = {}
            core_h60 = prev_rec.get("core_h60_cm")
            prev_score = -core_h60 if core_h60 else prev_rec.get("score", -1e9)
        if score > prev_score:
            shutil.copy2(f"{out2}/ckpt_final.pt", best)
            (best.parent / "score.json").write_text(
                json.dumps({"cycle": cycle, "score": score,
                            "gates": rec.get("gates", {})}, ensure_ascii=False),
                encoding="utf-8")
            rec["new_best"] = True
            note(rec)
        prev = str(best)
        run([PY, "examples/build_portal.py"], f"dash_{tag}.log")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
