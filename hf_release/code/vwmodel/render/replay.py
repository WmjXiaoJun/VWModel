"""Render a prediction next to the ground truth inside Blender.

Layout: the ground-truth scene is placed at y = -3, the predicted scene at
y = +3, and one camera frames both, so a single render is the "vector vs video"
comparison the plan asks for (design doc 10.1).

    python -m vwmodel.render.replay --npz out/pred_vs_gt.npz --out out/pred_vs_gt.mp4
"""
from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np

BLENDER = r"C:\Program Files\Blender Foundation\Blender 5.0\blender.exe"
SCRIPT = Path(__file__).with_name("blender_replay.py")


def encode(frames, out: Path, fps: int) -> None:
    """PNG frames -> mp4 (raw RGB frames for ffmpeg), gif fallback."""
    from PIL import Image

    imgs = []
    for f in frames:
        with Image.open(f) as im:
            imgs.append(im.convert("RGB"))
    size = imgs[0].size
    try:
        import imageio_ffmpeg

        writer = imageio_ffmpeg.write_frames(str(out), size, fps=fps, codec="libx264",
                                             pix_fmt_out="yuv420p", macro_block_size=None)
        writer.send(None)
        for im in imgs:
            writer.send(im.tobytes())
        writer.close()
        return
    except Exception:
        imgs[0].save(out.with_suffix(".gif"), save_all=True, append_images=imgs[1:],
                     duration=int(1000 / fps))


def render(npz_path: str, out_path: str, fps: int = 30, res=(640, 480),
           frames: int | None = None, blender: str = BLENDER, engine: str = "BLENDER_EEVEE",
           max_frames: int | None = None, layout: str = "side", parts=None) -> str:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # unique per render: a stale or truncated frame from an interrupted run must
    # never be picked up by the encoder
    import uuid
    frames_dir = str((out.parent / (out.stem + "_frames_" + uuid.uuid4().hex[:8])).resolve())
    job = {"npz": str(Path(npz_path).resolve()), "out": str(out.resolve()),
           "frames_dir": frames_dir, "fps": fps, "res": list(res), "frames": frames,
           "engine": engine, "max_frames": max_frames, "layout": layout}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as fh:
        job_path = fh.name
    if parts is not None:
        # compound bodies: [N, P, 7] (shape index, half xyz, local offset xyz);
        # written next to the job file so Blender can read them
        parts_path = Path(job_path).with_suffix(".parts.npy")
        np.save(parts_path, np.asarray(parts, np.float32))
        job["parts_path"] = str(parts_path.resolve())
    with open(job_path, "w", encoding="utf-8") as fh:
        json.dump(job, fh)
    cmd = [blender, "-b", "--factory-startup", "--python", str(SCRIPT), "--", job_path]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    frames = [f for f in sorted(Path(frames_dir).glob("*.png")) if f.stat().st_size > 0]
    if proc.returncode != 0 or not frames:
        raise RuntimeError(f"render failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-2000:]}")
    encode(frames, out, fps)
    return str(out)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", default="out/pred_vs_gt.mp4")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--res", default="640x480")
    ap.add_argument("--max-frames", type=int, default=None)
    a = ap.parse_args(argv)
    w, h = (int(x) for x in a.res.lower().split("x"))
    path = render(a.npz, a.out, fps=a.fps, res=(w, h), max_frames=a.max_frames)
    print("wrote", path)


if __name__ == "__main__":
    main()
