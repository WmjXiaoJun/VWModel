"""Blender 5.x headless backend.

Spawning a Blender process costs ~1 s, so scenes are always submitted in
batches: one process builds and simulates many scenes, writing one npz each.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from vwmodel import schema
from vwmodel.factory.backends.base import Backend, Trajectory
from vwmodel.factory.spec import SceneSpec

DEFAULT_BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"
REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "vwmodel" / "factory" / "blender_scripts" / "run_batch.py"


class BlenderBackend(Backend):
    name = "blender"

    def __init__(self, blender_exe: str | None = None, batch_size: int = 32, verbose: bool = False):
        self.blender_exe = blender_exe or os.environ.get("BLENDER_EXE", DEFAULT_BLENDER)
        self.batch_size = batch_size
        self.verbose = verbose
        if not Path(self.blender_exe).exists():
            raise FileNotFoundError(f"blender not found: {self.blender_exe}")

    def rollout(self, specs: list[SceneSpec]) -> list[Trajectory]:
        out: list[Trajectory] = []
        for start in range(0, len(specs), self.batch_size):
            out.extend(self._run_batch(specs[start:start + self.batch_size]))
        return out

    def _run_batch(self, specs: list[SceneSpec]) -> list[Trajectory]:
        tmp = Path(tempfile.mkdtemp(prefix="vw_"))
        try:
            spec_paths = []
            for i, s in enumerate(specs):
                p = tmp / f"spec_{i:04d}.json"
                s.write(str(p))
                spec_paths.append(str(p))
            job = {
                "specs": spec_paths,
                "out_dir": str(tmp),
                "workdir": str(REPO_ROOT),
                "blender": self.blender_exe,
            }
            job_path = tmp / "job.json"
            job_path.write_text(json.dumps(job), encoding="utf-8")
            cmd = [self.blender_exe, "-b", "--factory-startup", "--python", str(SCRIPT), "--", str(job_path)]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
            if proc.returncode != 0:
                raise RuntimeError(f"blender failed:\n{proc.stdout[-4000:]}\n{proc.stderr[-4000:]}")
            trajs = []
            for i, s in enumerate(specs):
                npz = tmp / f"spec_{i:04d}.npz"
                if not npz.exists():
                    raise RuntimeError(f"missing output {npz}\n{proc.stdout[-3000:]}")
                trajs.append(self._load(npz, s))
            return trajs
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @staticmethod
    def _load(path: Path, spec: SceneSpec) -> Trajectory:
        with np.load(path) as d:
            meta = json.loads(str(d["meta_json"]))
            traj = Trajectory(
                static=d["static"].astype(np.float32),
                pos=d["pos"].astype(np.float32),
                quat=d["quat"].astype(np.float32),
                linvel=d["linvel"].astype(np.float32),
                angvel=d["angvel"].astype(np.float32),
                action=d["action"].astype(np.float32),
                glob=d["glob"].astype(np.float32),
                mask=d["mask"].astype(bool),
                meta=meta,
            )
        return traj.validate()
