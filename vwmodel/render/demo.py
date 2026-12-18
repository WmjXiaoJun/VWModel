"""One-shot comparison demo: model rollout -> npz -> Blender render -> mp4."""
from __future__ import annotations

import argparse
from pathlib import Path

from vwmodel.render.make_comparison import build_comparison
from vwmodel.render.replay import render


def run(ckpt: str, root: str, episode: int, horizon: int, out_dir: str,
        device: str = "cuda", res: tuple[int, int] = (640, 480), fps: int = None,
        stride: int = 1, layout: str = "side") -> dict:
    fps = int(fps or max(1, 60 // stride))   # one rendered frame per stride physics frames
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    npz = out / f"comparison_ep{episode}_h{horizon}.npz"
    build_comparison(ckpt, root, episode=episode, horizon=horizon, out=str(npz),
                     device=device, stride=stride)
    video = render(str(npz), str(out / f"pred_vs_gt_ep{episode}_h{horizon}.mp4"), fps=fps, res=res,
                   layout=layout)
    return {"npz": str(npz), "video": video}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--root", default="data/shards_big")
    ap.add_argument("--episode", type=int, default=0)
    ap.add_argument("--horizon", type=int, default=60)
    ap.add_argument("--out", default="out/demo")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--res", default="640x480")
    ap.add_argument("--fps", type=int, default=0, help="0 = real time for the given stride")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--layout", default="side", choices=["side", "overlay"])
    a = ap.parse_args(argv)
    w, h = (int(x) for x in a.res.lower().split("x"))
    print(run(a.ckpt, a.root, a.episode, a.horizon, a.out, a.device, (w, h), a.fps,
              stride=a.stride, layout=a.layout))


if __name__ == "__main__":
    main()
