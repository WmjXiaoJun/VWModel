"""Packing raw episodes into fixed-size shards + manifest."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from vwmodel import schema

ARRAY_SPEC = {
    "pos": (np.float16, 3),
    "quat": (np.float16, 4),
    "linvel": (np.float16, 3),
    "angvel": (np.float16, 3),
    "action": (np.float16, 6),
}


def _pad(a: np.ndarray, t_len: int, n_max: int, trailing: int, dtype) -> np.ndarray:
    """[T,n,*] or [n,*] -> [T,n_max,*] / [n_max,*], zero padded."""
    if a.ndim == 3:
        out = np.zeros((t_len, n_max, trailing), dtype)
        n = a.shape[1]
        out[:, :n] = a[:, :n]
    else:
        out = np.zeros((n_max, trailing), dtype)
        out[: a.shape[0]] = a[:]
    return out


def pack(raw_dir: str, out_dir: str, shard_size: int = 512, n_max: int = schema.MAX_ENTITIES,
         epoch: int = 0) -> dict:
    raw_all = sorted(Path(raw_dir).glob("ep_*.npz"))
    # an interrupted copy can leave a zero-byte episode behind; skipping beats
    # aborting a 40-minute pack on one bad file
    raw, skipped = [], 0
    for p in raw_all:
        if p.stat().st_size == 0:
            skipped += 1
            continue
        raw.append(p)
    if skipped:
        print(f"skipping {skipped} empty episode file(s) in {raw_dir}")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    episodes_meta, shards_written = [], []
    flux = 0
    for s_idx, start in enumerate(range(0, len(raw), shard_size)):
        chunk = raw[start:start + shard_size]
        b = len(chunk)
        t_len = None
        buf = {k: [] for k in ["pos", "quat", "linvel", "angvel", "action"]}
        static, glob, emask, tmask, meta = [], [], [], [], []
        loaded = []
        for p in chunk:
            try:
                d = np.load(p, allow_pickle=False)
                d["pos"].shape
                loaded.append((p, d))
            except Exception as exc:
                print(f"skipping unreadable {p.name}: {type(exc).__name__}")
        if not loaded:
            continue
        b = len(loaded)
        for p, d in loaded:
            with d:
                t = int(d["pos"].shape[0])
                t_len = t if t_len is None else t_len
                for k, (dt, tr) in ARRAY_SPEC.items():
                    buf[k].append(_pad(d[k].astype(np.float32), t, n_max, tr, dt))
                static.append(_pad(d["static"].astype(np.float32), t, n_max, schema.STATIC_DIM, np.float32))
                glob.append(d["glob"].astype(np.float32))
                emask.append(np.arange(n_max) < d["pos"].shape[1])
                tmask.append(d["mask"].any(axis=1))
                meta.append(json.loads(str(d["meta_json"])))
        t_len = int(t_len)
        arrays = {k: np.stack(v) for k, v in buf.items()}
        arrays["static"] = np.stack(static)
        arrays["glob"] = np.stack(glob)
        arrays["entity_mask"] = np.stack(emask)
        arrays["time_mask"] = np.stack(tmask)
        name = f"shard_{s_idx:05d}.npz"
        np.savez(out / name, **arrays)
        sha = hashlib.sha256((out / name).read_bytes()).hexdigest()
        shards_written.append({"file": name, "sha256": sha, "n": b})
        episodes_meta.extend([{"shard": s_idx, "index": i, **m} for i, m in enumerate(meta)])
        flux += b
        print(f"shard {name} n={b} T={t_len} N={n_max} size={os_size(out / name) / 1e6:.1f} MB")

    def _ep_meta(key):
        vals = sorted({e.get(key) for e in episodes_meta if e.get(key) is not None})
        return vals[0] if len(vals) == 1 else vals

    manifest = {
        "schema_version": schema.SCHEMA_VERSION,
        "epoch": epoch,
        "n_episodes": flux,
        "n_max": n_max,
        "shards": shards_written,
        "episodes": episodes_meta,
        "physics": {
            "fps": _ep_meta("fps"),
            "substeps": _ep_meta("substeps"),
            "iterations": _ep_meta("iterations"),
            "contact_tol": _ep_meta("contact_tol"),
            "action_mode": _ep_meta("action_mode"),
        },
        "backend": _ep_meta("backend"),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    (out / "stats.json").write_text(json.dumps(compute_stats(out / "manifest.json", out), indent=1), encoding="utf-8")
    return manifest


def os_size(p: Path) -> float:
    return float(p.stat().st_size)


def compute_stats(manifest_path: Path, shard_dir: Path) -> dict:
    """Per-channel mean/std over valid entities (quat channels are left neutral)."""
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    acc = {k: [0.0, 0] for k in ("pos", "linvel", "angvel")}
    inc_sq, inc_n = 0.0, 0
    for sh in man["shards"]:
        with np.load(shard_dir / sh["file"], allow_pickle=False) as d:
            em = np.asarray(d["entity_mask"]).astype(np.float64)     # [B, N]
            n_valid = int(em.sum())
            t_steps = np.asarray(d["pos"]).shape[1]
            for k in acc:
                x = np.asarray(d[k], np.float64) * em[:, None, :, None]
                acc[k][0] += float((x ** 2).sum())
                acc[k][1] += n_valid * t_steps * 3
            p = np.asarray(d["pos"], np.float64)
            dp = (p[:, 1:] - p[:, :-1]) * em[:, None, :, None]
            inc_sq += float((dp ** 2).sum())
            inc_n += int(dp.size)
    out = {"mu": [0.0] * schema.DYN_DIM, "sigma": [1.0] * schema.DYN_DIM,
           "n": sum(v[1] for v in acc.values()),
           "sigma_pos_inc": float(np.sqrt(inc_sq / inc_n)) if inc_n else 0.01}
    for k, sl in (("pos", schema.D_POS), ("linvel", schema.D_VEL), ("angvel", schema.D_OMEGA)):
        s, n = acc[k]
        rms = float(np.sqrt(s / n)) if n else 1.0
        for i in range(sl.start, sl.stop):
            out["sigma"][i] = rms if rms > 1e-6 else 1.0
    return out
