# AI 生成视频提示词（给用户）— 2026-12-20

**可以，AI 生成的视频你先给我看就行。** 但先约定用途：
- **能做**：目视检查类别/材质/动作、YOLO/分割/跟踪的定性或小规模评测、真实外观的 domain transfer 评测、
  视频帧的 2D 检测演示。
- **不能做**：物理真值。AI 视频没有可靠的 mass/friction/restitution、没有 3D 真值、没有 contact 标签，
  运动常常不守物理；**不要把 AI 视频当 ENTIA 的状态监督或去反推物理参数**。
  主训练仍用 MuJoCo（v11 + v12 + class pilot）；真实/生成视频只做感知层或定性检查。

如果你要生成用于 **YOLO 检测/跟踪 eval** 的片段，优先按下面这组 prompt；最后我会做抽帧、统计检测/跟踪是否稳定。

---

## 通用要求（每段都遵守）

- 16:9，1280×720 或 1920×1080，**30 fps，4–6 秒，实时速度（不要慢动作）**。
- **固定机位**（tripod / locked-off camera），不推不拉不摇不切镜；物体始终完整在画面内。
- 物理事件只做**一个**：要么 drop（自由落下、反弹），要么 slide/roll（轻推后滑/滚）。
- **不要出现人、手、字幕、logo、水印、音乐**；只出现一个目标物体 + 地面/桌面。
- 画面里放一个 10 cm 黑白棋盘格（或 1 m 标尺）作为尺度参考；真实感光照、清晰对焦。
- 同一组对照（例如不同地板材质）用**完全相同的机位、构图、动作和时长**，只换环境材质。

通用 negative prompt（支持就填）：

```
people, hands, text, watermark, logo, subtitles, camera motion, zoom, cuts,
slow motion, time-lapse, morphing object, extra balls, duplicate objects,
flickering, unnatural bouncing, motion blur, low resolution, cartoon, painting
```

---

## A. 篮球（wood floor，官方 1.8 m 落球）

**A1 — `basketball_wood_drop`**

```
Photorealistic fixed tripod side view, 16:9, 30 fps, 6 seconds, real time.
A standard FIBA size-7 orange leather basketball, about 24 cm diameter,
starts suspended motionless 1.8 m above a clean, glossy oak gym floor and is
released from rest at frame one. It falls straight down, hits the floor near
the centre, and bounces vertically two or three times with gradually lower
bounces; it stays in frame. A small 10 cm black-and-white checkerboard card
lies flat on the floor beside the landing spot for scale. Even gym lighting,
locked camera, sharp focus, no people, no hoop, no net, no hands, no text,
no watermark, no slow motion, no cuts.
```

**A2 — `basketball_wood_roll`**

```
Photorealistic fixed tripod eye-level wide shot, 16:9, 30 fps, 5 seconds,
real time. One standard FIBA size-7 orange leather basketball on a clean
varnished oak gym floor. It starts at rest at the left third of the frame,
then rolls slowly to the right with a gentle, steady speed, making two or
three natural rotations; it never leaves the floor. A 10 cm checkerboard
scale card lies on the floor next to its path. Locked-off camera, even
lighting, no people, no hands, no text, no watermark, no cuts, no slow motion.
```

地板材质对照版：把上面 A1/A2 的 `clean, glossy oak gym floor` 换成一下列出的某一种；别的描述不动：
`matte light-gray ceramic tile floor with thin grout lines`、`smooth poured concrete floor`、
`short dark-gray carpet`、`dense natural green grass`.

---

## B. 足球（grass）

**B1 — `soccer_grass_drop`**

```
Photorealistic fixed tripod side view, 16:9, 30 fps, 6 seconds, real time.
A standard size-5 white-and-black soccer ball, about 22 cm diameter, starts
suspended motionless 2.0 m above a well-kept natural green grass pitch and is
released from rest at frame one. It falls straight down and bounces two or
three times on the grass with clearly lower rebounds; the ball stays fully in
frame. A small 10 cm black-and-white scale card lies flat on the grass beside
the landing spot. Overcast daylight, locked camera, sharp focus, no people,
no hands, no goalpost, no text, no watermark, no slow motion, no cuts.
```

**B2 — `soccer_grass_roll`**

```
Photorealistic fixed tripod low wide shot, 16:9, 30 fps, 5 seconds, real
time. A standard size-5 white-and-black soccer ball starts at rest at the
left third of the frame on natural green grass and rolls slowly to the right,
turning naturally two or three times. It never leaves the ground. A 10 cm
checkerboard scale card lies beside its path. Locked camera, overcast
daylight, no people, no hands, no text, no watermark, no cuts, no slow motion.
```

---

## C. 玻璃杯与桌子材质

玻璃杯只做**低能量、不碎**的演示（ENTIA 目前没有断裂模型）。

**C1 — `glass_cup_table_slide`（桌面材质变体）**

```
Photorealistic fixed tripod side view, 16:9, 30 fps, 4 seconds, real time.
A clear, empty, thin-walled glass tumbler about 14 cm tall and 9 cm wide
stands upright near the centre of a clean warm solid-oak dining tabletop.
From the right edge of the frame it is gently pushed horizontally so that it
slides about 15 cm across the tabletop and tips slightly, without falling or
breaking. A 10 cm checkerboard scale card stands behind it on the table.
Locked camera, soft daylight, sharp focus, no people, no hands, no text,
no watermark, no cuts, no slow motion.
```

桌面材质对照版：把 `clean warm solid-oak dining tabletop` 替换为：
`clear tempered-glass tabletop with visible edge polish`、
`brushed stainless-steel tabletop`、
`matte black ABS plastic tabletop`。

**C2 — `glass_cup_table_drop`（低高度、不碎）**

```
Photorealistic fixed tripod side view, 16:9, 30 fps, 3 seconds, real time.
A clear empty glass tumbler about 14 cm tall and 9 cm wide starts 12 cm
above a clean warm solid-oak dining tabletop and is released from rest. It
lands upright on the tabletop, wobbles once, and settles; it does NOT break
and does not fall off the table. A 10 cm black-and-white scale card stands
on the table beside it. Locked camera, soft daylight, sharp focus, no
people, no hands, no text, no watermark, no cuts, no slow motion.
```

**C3 — `glass_cup_floor_slide`（瓷砖/木地板，只做滑动，不摔）**

```
Photorealistic fixed tripod low side view, 16:9, 30 fps, 4 seconds, real
time. A clear empty glass tumbler about 14 cm tall and 9 cm wide starts
upright on a pale oak hardwood floor, is gently nudged sideways, slides
about 12 cm, wobbles slightly, and stays upright. It does not fall, tip over,
or break. A 10 cm checkerboard scale card lies on the floor beside it.
Locked camera, soft daylight, no people, no hands, no text, no watermark,
no cuts, no slow motion.
```

更换地板：`pale oak hardwood floor` → `matte light-gray ceramic tile floor with thin grout lines`、
`smooth poured concrete floor`、`short dark-gray carpet`、`dense natural green grass`。

---

## D. 材料/纹理素材（可单独出 1 个 2 秒静态镜头）

每个镜头：`top-down or 45-degree close view, fixed camera, 2 seconds, no object, even lighting,
a 10 cm black-and-white checkerboard on the surface for scale`：

- 地板：`warm oak gym floor` / `light-gray ceramic tile with grout` / `smooth poured concrete` /
  `short dark-gray carpet` / `dense natural green grass`
- 桌面：`solid oak tabletop` / `clear tempered glass tabletop` / `brushed stainless steel tabletop` /
  `matte black ABS plastic tabletop`

材质镜头不提供物理标签；它只用于看材质外观、做 YOLO/分割 materials 的定性检验，
以及给之后的 3DGS/渲染做参考。

---

## 你给我视频时请一起给

1. 文件（放 `data/ai_videos/` 或直接贴下载链接）；**保留原视频**，不要只发压缩截图。
2. 用了哪条 prompt（编号 A1/B1/C1… 或你的改写）。
3. 生成工具 + 模型版本 + seed（若可查）、分辨率、fps、时长、是否慢动作。
4. 最好同一 prompt 抽 2–3 个 seed；材料对照保持机位/构图一致。

我先做：抽帧 → 看类别/材质是否稳定 → 看运动是否物理合理 → 如已接 YOLO，用它做检测/跟踪的定性评测；
但不会把这些视频用作 ENTIA 的 3D/物理真值。
