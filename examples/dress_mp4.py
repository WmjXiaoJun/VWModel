"""Add the ENTIA HUD to the demo videos (PIL, straight from mp4)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = Path("out/showcase2")
FONT = "C:/Windows/Fonts/msyhbd.ttc"
FONT_R = "C:/Windows/Fonts/msyh.ttc"


def font(size, bold=True):
    try:
        return ImageFont.truetype(FONT if bold else FONT_R, size)
    except Exception:
        return ImageFont.load_default()


def dress(mp4: Path, caption: str, name: str) -> Path:
    import imageio_ffmpeg
    gen = imageio_ffmpeg.read_frames(str(mp4))
    meta = next(gen)
    w, h = meta["size"]
    frames = [Image.frombytes("RGB", (w, h), b) for b in gen]
    out_frames = []
    for i, im in enumerate(frames):
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, w, 46], fill=(10, 14, 22))
        d.text((16, 8), "ENTIA", font=font(26), fill=(255, 255, 255))
        d.text((110, 16), caption, font=font(20, False), fill=(140, 170, 210))
        d.ellipse([w - 250, 16, w - 236, 30], fill=(90, 130, 230))
        d.text((w - 228, 10), "真值 GT", font=font(18, False), fill=(210, 225, 245))
        d.ellipse([w - 130, 16, w - 116, 30], fill=(230, 120, 60))
        d.text((w - 108, 10), "预测", font=font(18, False), fill=(210, 225, 245))
        d.rectangle([0, h - 26, w, h], fill=(10, 14, 22))
        d.text((16, h - 24), "t = %.2f s" % (i / 15.0), font=font(15, False),
               fill=(150, 170, 200))
        out_frames.append(im)
    dst = OUT / (name + "_hud.mp4")
    writer = imageio_ffmpeg.write_frames(str(dst), (w, h), fps=15,
                                         codec="libx264", macro_block_size=None)
    writer.send(None)
    for im in out_frames:
        writer.send(im.tobytes())
    writer.close()
    return dst


def main():
    items = json.load(open(OUT / "manifest2.json", encoding="utf-8"))
    for item in items:
        name = item["name"]
        src = OUT / (name + ".mp4")
        if not src.exists():
            continue
        dst = dress(src, item.get("caption", ""), name)
        print("dressed", dst.name, flush=True)


if __name__ == "__main__":
    main()
