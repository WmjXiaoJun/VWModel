"""Add a HUD (title, legend, live error) to the rendered demo frames and re-encode."""
from __future__ import annotations

import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = "out/showcase2"
FPS = 15


CJK = ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "simsun.ttc")


def font(size, bold=False):
    for name in (("msyhbd.ttc", "simhei.ttf") if bold else CJK):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    return ImageFont.load_default()


def overlay(frame_path, out_path, title, subtitle, frame_idx, n_frames, err_px):
    img = Image.open(frame_path).convert("RGB")
    w, h = img.size
    d = ImageDraw.Draw(img, "RGBA")
    d.rectangle([0, 0, w, 64], fill=(10, 14, 24, 170))
    d.text((18, 10), title, font=font(24, True), fill=(255, 255, 255))
    d.text((18, 40), subtitle, font=font(14), fill=(150, 190, 255))
    lx = w - 232
    d.ellipse([lx, 16, lx + 14, 30], fill=(70, 120, 200))
    d.text((lx + 22, 14), "真值 ground truth", font=font(14), fill=(220, 228, 245))
    d.rectangle([lx, 40, lx + 14, 54], fill=(214, 130, 60))
    d.text((lx + 22, 38), "预测 prediction", font=font(14), fill=(240, 200, 160))
    bar_y = h - 26
    d.rectangle([0, bar_y - 6, w, h], fill=(10, 14, 24, 160))
    frac = frame_idx / max(n_frames - 1, 1)
    d.rectangle([16, bar_y, 16 + (w - 32) * frac, bar_y + 6], fill=(90, 160, 255))
    d.text((16, bar_y + 10), "t = %.2f s" % (frame_idx / FPS), font=font(12),
           fill=(190, 200, 220))
    d.text((w - 210, bar_y + 10), "本帧最大误差 %5.1f cm" % err_px, font=font(12),
           fill=(255, 190, 140))
    img.save(out_path)


def main():
    manifest = json.load(open(os.path.join(OUT, "manifest.json"), encoding="utf-8"))
    import imageio_ffmpeg

    for item in manifest:
        name = item["name"]
        frames_dir = os.path.join(OUT, name + "_frames")
        files = sorted(f for f in os.listdir(frames_dir) if f.endswith(".png"))
        data = np.load(os.path.join(OUT, name + ".npz"))
        gt, pr = data["pos"][0], data["pos"][1]
        mask = data["mask"][0].astype(bool)
        dressed = os.path.join(OUT, name + "_hud")
        os.makedirs(dressed, exist_ok=True)
        for i, f in enumerate(files):
            k = min(i, len(gt) - 1)
            err = float(np.linalg.norm(pr[k][mask] - gt[k][mask], axis=-1).mean() * 100)
            overlay(os.path.join(frames_dir, f), os.path.join(dressed, f),
                    "ENTIA", item["caption"], i, len(files), err)
        path = os.path.join(OUT, name + "_hud.mp4")
        first = np.asarray(Image.open(os.path.join(dressed, files[0])))
        size = (first.shape[1], first.shape[0])
        writer = imageio_ffmpeg.write_frames(str(path), size, fps=FPS,
                                             codec="libx264")
        writer.send(None)
        for f in files:
            writer.send(np.asarray(Image.open(os.path.join(dressed, f))).tobytes())
        writer.close()
        item["video_hud"] = path.replace("\\", "/")
        print("dressed", name, flush=True)
    json.dump(manifest, open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
