# AI 视频 QC — 2026-12-20（7 条核心片段）

审核 `data/ai_videos/`：`minimax-h3`，文生视频，无 seed；1344×768，**24 fps**（非请求的 30 fps），
原始时长 4.46–6.58 s；`silent/` 为 `-an -c copy` 视觉无改动版。逐条抽帧图在 `_qc/*_sheet.jpg`；
生成记录见 `data/ai_videos/MANIFEST_2026-12-20.md`。

## 1. 逐条观察（我看抽帧图后的独立判断）

| 编号 | 文件 | 帧数/时长 | 观察 | QC 结论 |
|---|---|---:|---|---|
| A1 | basketball_wood_drop | 158 / 6.58s | 机位高俯视而非 side view；球在画面中横向漂移，没有清晰固定落点和 1.8m 下落全程；棋盘格存在，无人物/水印 | **不合格（物理演示）**；仅可做检测/外观样本 |
| A2 | basketball_wood_roll | 124 / 5.17s | 球朝镜头滚来并变大，不是横向 left→right；背景出现篮筐/篮架（prompt 明确 no hoop） | **部分可用**；不适合横向滚动/3D 评测 |
| B1 | soccer_grass_drop | 158 / 6.58s | 阴天自然草地、固定机位、球从上方落下并反弹，落点在前方，棋盘卡在旁；背景树林可接受 | **可用（定性）** |
| B2 | soccer_grass_roll | 124 / 5.17s | 左侧起滚向右、有自然转动、棋盘卡、机位固定；末段球靠近镜头偏大但仍在画面 | **可用（定性）** |
| C1 | glass_cup_table_slide | 107 / 4.46s | 橡木桌面、玻璃杯横向滑过并轻微摇摆未倒；无手入画；棋盘卡在后方但比例不可信 | **可用（定性）** |
| C2 | glass_cup_table_drop | 107 / 4.46s | 低高度释放，落地后倾斜摇摆再立稳，未碎未倒；棋盘卡 | **可用（定性）** |
| C3 | glass_cup_floor_slide | 107 / 4.46s | 浅橡木地板、杯子滑约十余厘米、未倒未碎、无手 | **可用（定性）** |

其他事实：
- 所有视频 24 fps；若下游按 30 fps 做速度/时间换算会错 25%，必须先按实际 fps 重采样/标定。
- 模型生成的棋盘格**尺寸不可信**（C1 明显过大），只能当“有参照物”，不能用量化标定。
- 无法控 seed；材料对照版未生成（同一 prompt 重跑构图不可保证一致）。
- `_qc` 拼图已经由生成者做好；我复核了 7 张图和 manifest，未修改视频。

## 2. 可做什么 / 不可做什么

- **可做**：YOLO/分割的零样本检测定性检查、跟踪稳定性、人工类别/材质外观审核、看起来像什么的 demo；
  作为域外观参考。
- **不可做**：ENTIA 的 3D 状态监督（没有 pos/quat/vel）、质量/摩擦/恢复系数真值、contact 标签；
  AI 运动不守恒（A1/A2 已见明显不符合 prompt）。**不要**从这些视频反推物理参数或当作 benchmark GT。
- 没有 2D bbox 标注；若要训练 YOLO，优先用 MuJoCo 自渲染的精确标注图，AI 视频用于真实感 eval/demo。

## 3. 建议重拍（若还要补 A1/A2）

**A1 改法**：低机位 side view（tripod at 0.6m height），球从画面顶边中心进入并竖直下落；plain gym wall background, no hoop/crowd；
强调 "ball falls straight down at the centre; fixed camera; no sideways drift"。

**A2 改法**： "ball starts at the left third and rolls left to right across the frame, camera locked, plain gym wall, no hoop"；
避免"toward the camera"。

B/C 五条先保留即可；27 条原始/静音文件、manifest 和 `_qc` 都在 `data/ai_videos/`。
