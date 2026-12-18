"""Contact sheet: one frame per demo, so the whole gallery is visible in a single image."""
import json
import os

from PIL import Image, ImageDraw, ImageFont

OUT = "out/showcase2"
items = json.load(open(os.path.join(OUT, "manifest.json"), encoding="utf-8"))
order = ["branch_0.2", "branch_0.5", "branch_1.0", "branch_2.0",
         "long_h30", "fam_stack", "fam_scatter", "fam_pile"]
by = {i["name"]: i for i in items}

COLS, ROWS = 4, 2
TW, TH = 360, 270
PAD = 14
LABEL = 30


def font(size, bold=False):
    for n in (("msyhbd.ttc",) if bold else ("msyh.ttc", "simhei.ttf")):
        try:
            return ImageFont.truetype(n, size)
        except Exception:
            continue
    return ImageFont.load_default()


W = COLS * TW + (COLS + 1) * PAD
H = ROWS * (TH + LABEL) + (ROWS + 1) * PAD + 46
sheet = Image.new("RGB", (W, H), "#080b12")
d = ImageDraw.Draw(sheet)
d.text((PAD, 12), "ENTIA — 演示总览", font=font(22, True), fill="#eaf0ff")

for idx, name in enumerate(order):
    col, row = idx % COLS, idx // COLS
    x = PAD + col * (TW + PAD)
    y = 46 + PAD + row * (TH + LABEL + PAD)
    frames = os.path.join(OUT, name + "_hud")
    files = sorted(f for f in os.listdir(frames) if f.endswith(".png"))
    pick = files[int(len(files) * 0.66)]
    img = Image.open(os.path.join(frames, pick)).convert("RGB").resize((TW, TH))
    sheet.paste(img, (x, y))
    cap = by[name]["caption"]
    err = by[name]["final_error_cm"]
    d.text((x + 2, y + TH + 5), "%s   %.1f cm" % (cap, err), font=font(13),
           fill="#8da3c9")

path = os.path.join(OUT, "contact_sheet.png")
sheet.save(path)
print("wrote", path, sheet.size)
