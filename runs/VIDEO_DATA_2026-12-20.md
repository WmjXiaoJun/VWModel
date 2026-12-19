# ENTIA 图像/视频数据：可行性、许可与最省力合法路线（2026-12-20）

- **任务**：task-6（负责人：video-data-scout）。回答用户“最后找不同的视频、网上很多视频和图片随便找找然后做就行”的可行性与许可问题。
- **日期**：2026-12-20。以下许可、规模、类别均在当日核对；许可证会变化，正式使用前请存档复核。
- **范围**：只读本地契约与报告，联网只查官方网页/许可/类表；只写 `_scratch/video_data_probe/` 和本报告。**没有下载任何图像/视频数据集，没有修改 `vwmodel/` 代码，没有训练。** 本次落盘的小文件仅为类表、许可 PDF 和下载约 1.3 MB 的元数据（清单见附录 A）。
- **证据等级**：**★** = 官方许可页/官方 README 原文已读；**○** = 官方类表、官方配置或官方页面元数据已核对；**△** = 二手信息或本次未逐项核实（不能当成定论）。
- **关联**：[YOLO_TO_ENTIA.md](../YOLO_TO_ENTIA.md)（task-4：YOLO 与物理属性缺口）；[DATA_SOURCES_2026-12-20.md](DATA_SOURCES_2026-12-20.md)（task-3：MuJoCo 轨迹数据）；[NEXT_STAGE.md](../NEXT_STAGE.md) §8（感知路线的当前验收口径）。
- **免责声明**：这是技术尽调，不是法律意见；商用、公开发布或再分发前请法务复核。

---

## 0. 结论先行（决策者版）

**一句话**：这条路线可以“合法地做 YOLO 2D 感知 + 自己渲染 3D 真值 + 小规模真实验证”，但**不能靠公开图片/视频直接得到 ENTIA 需要的物理状态监督，更不应该“随手抓 YouTube / 网图”**。

1. **最省力合法路线**：① COCO 2017 + COCO-Stuff 做 2D 检测/语义基线；② 自有 MuJoCo 渲染五个目标类 + 不同材质地板，同时产出 2D box/mask 与精确 3D 状态；③ 少量许可清晰、可追溯的真实图片做真实域评测；需要区分篮球/足球细类时加 LVIS v1.0（或仅在学术条款可接受时用 Objects365）。**不需要也不建议**一上来下载 COCO train 18 GB、Objects365 712 GB 或 Ego4D 7 TB。
2. **“网上随便找 / 抓 YouTube”不能作为数据路线**：YouTube ToS 禁止未授权下载、复制、批量自动抓取；上传者保留版权；即使 Kinetics 的标注常标 CC BY 4.0，其原始视频也是“公开在 YouTube、仍受各自单独许可约束”。此外还有肖像、家庭内景、车牌、儿童等个人信息与同意问题。
3. **“公开可获取”不等于“开放许可”；“标注是 CC BY 4.0”不等于“图片也是”**：COCO/LVIS/Open Images/Objects365 的标注是 CC BY 4.0，但图片仍归原权利人（Flickr 条款）；Objects365 写明 **academic purpose only** 且图像不得再分发；ADE20K 图片仅限**非商业研究与教育**并需申请；Ego4D / Something-Something V2 是**各自协议**（审批/研究专用）；只有 CLEVRER（CC0）、Physion/++（MIT）、Kubric 代码（Apache-2.0）相对宽松。
4. **类别覆盖不整齐，没有一个数据集同时覆盖五类**：COCO 只有粗类 `sports ball`（没有 basketball / soccer ball），也没有 floor；Open Images V7 的 600 个 boxable 类**没有 Basketball、没有 Floor**（有 Football、Coffee cup、Mug、Wine glass、Table；图像级/点级才有 Basketball/Floor，不能当检测框）；LVIS 有 basketball、soccer ball、cup/wineglass/glass、dining table，但没有 floor；Objects365 有 Basketball/Soccer/Cup/Dining Table，但没有 floor；floor 只能从 COCO-Stuff（floor-wood/tile/stone/marble/other 等）或 ADE20K（floor，不细分材质）做**语义分割**。
5. **关键差距**：公开图像/视频数据集基本只到“2D 框/掩码/视频动作/物理事件”，**没有任何一个提供 ENTIA 需要的逐实体 `pos/quat/linvel/angvel` + `static(15)` 质量/摩擦/恢复/阻尼 + 6 维 action + 接触**。最接近的是合成数据：CLEVRER（CC0，2 万段，有逐帧 location/orientation/velocity/angular_velocity 与碰撞事件，但只有简单几何体）、Physion/++（有 OCP 接触标签；PhysionTest-Complete 的 HDF5 还含深度/法线/光流/分割/逐帧物理状态；但也是合成、非目标类）。**2D YOLO 输出不能直接喂 ENTIA**：当前 schema 没有 class 槽位，且 2D 框缺少深度、3D 位姿/尺寸、速度、材料参数、action 与接触。
6. **推荐顺序（公开来源）**：① COCO 2017 + COCO-Stuff → ② LVIS v1.0 → ③ Open Images V7 → ④ ADE20K → ⑤ Objects365 → ⑥ Ego4D → ⑦ CLEVRER → ⑧ Physion/Physion++。**自建 MuJoCo 渲染是第 1 顺位的补充数据**（它不属于公开数据集，但最省事、无版权/隐私问题、且能提供 3D 真值）。Kinetics、YouTube 网图、未审计的 HuggingFace/Roboflow 镜像**不进推荐**。
7. **最小验证先做 2D**：先跑一个“COCO 预训练 YOLO → 少量自渲染图微调 → 真实 held-out 评测”的小闭环，分篮球/足球/玻璃杯/杯子/餐桌/不同材质地板报 AP 或 mIoU；玻璃杯必须单独看 mask 边界与混淆。**只有** 3D 状态误差达到“pos RMS ≲ 1 cm、linvel RMS ≲ 0.05 m/s，且把估计初态接进 ENTIA 后 h60 变差 ≤1 cm 且 ≤10%”（与 [YOLO_TO_ENTIA.md](../YOLO_TO_ENTIA.md) §5 / [NEXT_STAGE.md](../NEXT_STAGE.md) §8.1 一致），才谈“把视觉接进 ENTIA”；否则只能做定性/评测，不能宣称解决物理属性。

**可以直接对用户说的一句话**：可以先做“YOLO 认球/杯/桌/地板 + MuJoCo 合成 3D 监督”的小而干净的闭环；但公开视频和网图只能当评测/灵感，不能当 ENTIA 的状态真值，也不该从 YouTube 随便抓。

---

## 1. 本地契约：图像/视频在 pipeline 里能干什么、不能干什么

### 1.1 ENTIA 要的是“数值物理状态”，不是语义标签

以 `vwmodel/schema.py`（schema 1.1）和 [YOLO_TO_ENTIA.md](../YOLO_TO_ENTIA.md) §1 为准：

| 输入通道 | 维度 | 含义 |
|---|---:|---|
| `static` | 15 / 实体 | `log1p(mass)`、friction、restitution、lin_damp、ang_damp、etype one-hot(3)、half(3)、shape one-hot(4: box/sphere/cylinder/capsule) |
| `pos` | 3 / 实体 / 帧 | 世界坐标（m） |
| `quat` | 4（内部转 rot6） | wxyz，body→world |
| `linvel`、`angvel` | 3 + 3 / 实体 / 帧 | 线速度、角速度 |
| `action` | 6 / 实体 / 帧 | 外力/力矩；当前语料只写 `0:3` 力、`3:6` 全 0 |
| `glob` | 7 / 帧 | 重力、dt、use_gravity、phase、n_frac |
| `contact` | `[N,N]` 预测头 | **不是输入**；训练标签由 t+1 帧几何现算（0.02 m 容差），不是 MuJoCo contact manifold |

关键事实（前两份报告已核实，这里只列对“图像数据”有决定性的）：

- **没有 class 字段**；唯一的离散几何类别是 `shape` one-hot（4 种 primitive），不是“篮球/足球/玻璃杯/桌子/地板”的语义类；训练语料里没有图像、相机、深度或点云。
- 代码以 `entity_in.0.weight [128, 36]` 证明每实体的输入是 `static 15 + pos 3 + rot6 6 + linvel 3 + angvel 3 + action 6 = 36`；2D 检测器无法独立填满任何一行。
- 现有 `data/shards_v11`（94,534 集 / 185 shard）全是 MuJoCo 状态，没有类别/外观/相机；要给 class 用，需**新建独立感知数据/任务**，不能假装现有语料里已有类别标签。

### 1.2 2D YOLO 的输出为什么不能直接喂 ENTIA

YOLO 的原生输出是 `class + confidence + 2D bbox`；可选 mask、2D OBB、人体关键点也都仍在 2D 像素域。对照 ENTIA 的需求：

| ENTIA 需要 | 2D 图像/视频数据集能给？ | 还缺什么 |
|---|---|---|
| 语义 class | 训练后可给（但 schema 无 class 槽位） | 需要扩 schema/加 class prior；当前模型只有 shape |
| 3D `pos`、`quat`、half extents | 2D bbox / mask 只能给出视锥或像素区域 | 深度/尺度、3D 尺寸、朝向；单目相对深度没有 metric 尺度 |
| `linvel`、`angvel` | 没有；跟踪后可由 2D 轨迹差分得到像素速度 | 相机标定、3D 位置、遮挡、噪声；像素/秒不是 m/s；逐帧差分误差大 |
| mass、friction、restitution、damping | 没有；只能用类别先验或交互辨识 | 同类别实例差异、环境对（object-floor）差异；先验≠真值 |
| `contact` | 没有；bbox 重叠不是 3D 接触 | 3D 几何（OBB SAT/距离）；需要遮挡/深度 |
| `action`（6 维外力/力矩） | 没有；被动视频不含因果外力标签 | 需要实验设计、施加力记录、或系统辨识 |
| 相机/时间基/初始条件 | COCO 等静态图没有相机；视频有帧率但无标定 | 相机内外参、单位尺度、同步、dt / 128 帧 60 Hz 对齐 |

**结论**：仅 `class + bbox` 连合法输入都拼不出来。正确链条是：`YOLO 检测 → 分割/跟踪 → 深度/多视图/3D 位姿与尺寸 → 跟踪求速度 → class 先验（task-5）+ 交互辨识 → 几何接触 → 组装 36-D 输入`。这是独立的研究/工程任务，不是“换个数据集”能跳过的一步（详见 [YOLO_TO_ENTIA.md](../YOLO_TO_ENTIA.md) §2–§5）。

一个有用的误差量级（见 [YOLO_TO_ENTIA.md](../YOLO_TO_ENTIA.md) §3，只读扰动探针，不是 YOLO 结果）：初始 pos σ=1 cm 使 h6 0.345→1.39 cm、h60 10.64→10.97 cm；linvel σ=0.10 m/s 使 h60→12.14 cm；mass×2 在 scatter 上 11.38→13.68 cm。**视觉状态误差会直接吃掉现有约 10.6/13.5 cm 的 h60 余量**。

### 1.3 图像/视频可以合法承担的角色（以及不能）

| 可以（推荐） | 不能（不要宣称） |
|---|---|
| **YOLO 类别训练/微调**：2D bbox、实例 mask、可加 hard-negative、属性（occluded/truncated）分层 | **不能当 ENTIA 的状态真值**：没有逐实体 3D pos/quat/vel、无质量/摩擦/恢复/阻尼 |
| **分割/跟踪预训练**：实例分割（COCO/LVIS/Open Images）、语义分割（COCO-Stuff/ADE20K）、视频动作/表示预训练（需许可允许） | **不能当物理参数真值**：class 只能给先验分布，不是实例的 mass/μ/e |
| **感知评测**：真实域 per-class AP、mIoU、边界 IoU、混淆矩阵、材质/透明度分层 | **不能当 contact/action 标签**：2D 重叠、动作类别、物理“碰没碰”的 OCP 标签都不是 ENTIA 的 pair 级接触/6 维 action |
| **定性 domain transfer / failure analysis**：在许可的真实视频上看“能不能看到、跟不跟得住” | **不能直接喂 36-D 向量**；也不能用“视频动作类别”替代物理状态 |
| **物理推理辅助 benchmark**（CLEVRER、Physion/++）：当外部评测/辅助表示任务 | **不能把 Physion/CLEVRER 的合成轨迹当作真实 5 类监督**；类别、坐标系、尺度、物理参数都未对齐 |
| **自建/自渲染数据**：精确 2D/3D 标签、域随机化、材料/透明/镜面/地板变体 | 合成到真实的 domain gap 必须用真实 held-out 量化，不能口头“应该能泛化” |

> 设计上请把“感知数据”和“ENTIA 状态数据”分成两个数据集、两套 manifest。前者可以有小规模真实图 + 合成图；后者仍是 MuJoCo 自由刚体轨迹（task-3 路线）。

---

## 2. 候选数据集：许可、规模、标注与目标类覆盖

### 2.1 先把五类目标的口径定清楚（否则“有没有该类”会答错）

| 用户口语 | 建议的数据类名 | 说明 |
|---|---|---|
| 篮球 | `basketball` | COCO 只有 `sports ball`；LVIS/Objects365 有 `basketball` |
| 足球 / football | `soccer_ball`（明确不是 American football） | 英文 “football” 有歧义：LVIS 有 `soccer ball` 与 `football/football American`；Open Images 的 boxable `Football` 在 `Ball (Object)` 之下（是球类），究竟是 soccer 还是美式需看样本 |
| 玻璃杯 | `glass_cup` / `glass`（透明饮用杯）与 `cup`（泛指/陶瓷杯）、`wineglass` 分开 | LVIS：`cup`、`wineglass`、`glass/glass drink container/drinking glass`、`mug`、`teacup`；COCO：`cup`、`wine glass`；ADE20K：`glass`（150 类里没有 `cup`）；Open Images：`Coffee cup`、`Mug`、`Wine glass`，无 plain `Cup`/`glass` |
| 餐桌 | `dining_table` | COCO `dining table`；LVIS `dining table`/`kitchen table`/`coffee table`/`table`；Objects365 `Dining Table`；ADE20K 只有粗 `table`/`coffee table` |
| 地板 | `floor`（stuff）及材质：`floor_wood`、`floor_tile`、`floor_stone`、`floor_marble`、`carpet`/`rug`、`grass` 等 | **floor 是不可数 stuff，不是典型 YOLO 目标**；适合语义分割，不适合当 bbox 类。ADE20K 150 类只有单一 `floor`，不细分木/瓷砖/混凝土；COCO-Stuff 才有 `floor-wood/tile/stone/marble/other`、`carpet`、`rug` 等 |

**建议**：把“玻璃杯”设成一条独立的 hard slice（透明 vs 不透明、玻璃 vs 陶瓷、酒杯 vs 水杯），不要把它混进 `cup` 后只看总 AP；把地板按材质分组评估，因为各数据集的材质粒度不一致。

### 2.2 主候选总表（8 个，按本项目“最相关 + 最省力”排序）

> 许可栏的“标注”和“图像”必须分开读：**标注 CC BY 4.0 不会给图像重新授权**。下表的 URL 均指向官方入口，逐项出处见 §2.4。

| # | 数据集（官方入口） | 许可（核实） | 规模（官方口径） | 标注类型 | 获取 / 注册 | 本项目的推荐角色 |
|---:|---|---|---|---|---|---|
| 1 | [COCO 2017](https://cocodataset.org/) + [COCO-Stuff](https://github.com/nightrome/cocostuff) | 标注 **CC BY 4.0**；图像不在 COCO 名下，须守 Flickr ToS；COCO-Stuff 标注 CC BY 4.0 | COCO 2017：118K train / 5K val（另有 20K test-dev、20K test-challenge）；论文口径 328K 图、2.5M 实例；80 thing + 91 stuff；COCO-Stuff 164K 图、172 类 | 2D bbox、实例 mask、关键点、caption、panoptic/stuff 像素 mask | 官方直下，**无需注册**；train 18 GB / val 1 GB / annotations 241 MB / stuff maps 659 MB（COCO-Stuff 表） | **#1 主力 2D 基线 + floor-stuff 语义基线**；只有粗 `sports ball`、COCO 无 floor（用 COCO-Stuff） |
| 2 | [LVIS v1.0](https://www.lvisdataset.org/) | 标注 **CC BY 4.0**；图像沿用 COCO → Flickr ToS | 159,623 图（100K train / 20K val / 20K test-dev / 20K test-challenge）；**1,203 类**；约 200 万实例 mask | 实例 mask + bbox（长尾类） | COCO 2017 图像 + LVIS 标注；**无需注册** | **#2 细类首选**：basketball、soccer ball、cup/wineglass/glass、dining table 都有；无 floor；长尾类样本少，需统计 |
| 3 | [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) | 标注 **CC BY 4.0**；图像“listed as CC BY 2.0”，但官方明确不保证 → **逐图用 License 元数据核实** | 9,178,275 图；1.9M 密集标注图；**15.85M boxes / 600 类**；2.79M instance masks / 350 类；20,638 图像级类；5,827 点级类 | 2D bbox、实例 mask、关系/属性、点级、图像级 | CVDF 下载 / `downloader.py` 取子集；**无需注册** | **#3 大规模泛化与表/杯/Football 球类**；600 boxable 类**无 Basketball、无 Floor**，不适合作为篮球主类来源 |
| 4 | [ADE20K](https://ade20k.csail.mit.edu/) | 图像：**仅非商业研究/教育、需申请**；标注/软件：BSD-3 | 25,574 train / 2,000 val；150 个场景解析类（另有部件/实例标注） | 语义分割（主）、实例、部件 | 官网填表申请（非商业）；`ADEChallengeData2016.zip` | **#4 floor / table / glass 语义基线**；150 类无 basketball、无 cup；不适合商业；不要当检测主集 |
| 5 | [Objects365](https://www.objects365.org/) | 标注 CC BY 4.0，但官网写明 **academic purpose only**；图像不得再分发、须守 Flickr 条款 | v1：638K 图、10M box（ICCV 2019 论文）；2020 v2：1,742,289 train + 80,000 val；完整下载约 712 GB（Ultralytics 口径） | 2D bbox（365 类） | BAAI 平台**先注册**；非常适合做检测预训练但太大 | **#5 研究许可下的细类/预训练备选**：Basketball、Soccer、American Football、Cup、Wine Glass、Dining Table 都有；无 floor；**不下载全集** |
| 6 | [Ego4D](https://ego4d-data.org/docs/) | **自定义 Ego4D 许可**：须在 Lab22 审阅并签署（审批约 48 小时；凭证 14 天）；不是 CC 许可 | 3,600–3,670 小时；926/931 位佩戴者（官网/论文口径微差）；74 个地点、9 国；primary 约 **7.1 TB**（全量 30+ TB，annotations 约 2 GB） | 第一人称长视频 + narrations；FHO：pre/PNR/post 的手/物 2D box + state change 标签；5 个 benchmark 任务 | 必须先签协议、等凭证；CLI 取子集；**未授权不能看/下** | **#6 真实域定性/域迁移**；没有固定类表、没有通用 3D 状态；不是平衡检测训练集 |
| 7 | [CLEVRER](https://clevrer.csail.mit.edu/) | **CC0**（官方 README） | 20,000 段合成视频；5 s、128 帧、480×320；train 10K / val 5K / test 5K | 物体属性（color/material/shape）、逐帧运动轨迹（**location / orientation / velocity / angular_velocity**）、碰撞事件、四类 QA、物体 mask | 官方直下 | **#7 物理事件/轨迹辅助评测**；只有简单几何体（sphere/cube/cylinder），非目标类；不是 ENTIA 真值 |
| 8 | [Physion](https://physion-benchmark.github.io/) / [Physion++](https://dingmyu.github.io/physion_v2/) | **MIT**（论文 D&B 声明） | Physion：8 场景 ×（2,000 train + 150 test）；README 另称每场景 1K readout；Physion++：9 场景 × 4 属性（每个属性 2,000 train trials、192 readout、192 test） | 二值 OCP（两物体未来是否接触）；PhysionTest-Complete HDF5 还含深度/法线/光流/分割/逐帧物理状态；Physion++ 的 4 个 latent mechanical properties | 项目页直下；`PhysionTest-Core` 270 MB；Complete 380 GB | **#8 物理推理 benchmark**；合成、非目标语义类、主标签是事件级/属性级，不是 ENTIA 状态训练集 |

> “推荐顺序”是给**本项目**的采用顺序，不是论文质量排名：先保证有 2D 可训/可评测，再考虑细类与物理推理。真正开始做时：**COCO 基线 → 自渲染 MuJoCo 补目标类/3D → 真实 held-out 评测 →（可选）LVIS/Objects365 扩类 →（可选）Ego4D 定性 →（可选）CLEVRER/Physion++ 物理评测**。

### 2.3 目标类覆盖矩阵（已按官方 600/365/1203/150 类表逐名核对）

| 候选 | basketball | soccer ball / football | glass / cup | dining table | floor（及材质） |
|---|---|---|---|---|---|
| **COCO 2017** | ✗（只有 `sports ball`） | ✗（只有 `sports ball`） | ✓ `cup`、`wine glass` | ✓ `dining table` | ✗ |
| **COCO-Stuff** | 同 COCO（thing 复用） | 同 COCO | 同 COCO | ✓ `dining table`、`table` | ✓ `floor-wood`、`floor-tile`、`floor-stone`、`floor-marble`、`floor-other`，另有 `carpet`、`rug`、`pavement`、`grass`（语义 mask） |
| **Open Images V7（600 boxable）** | ✗（boxable 无；**图像级**有 `Basketball (Ball)`，点级只有 Basketball (Sport)/court/hoop 等，不能当框） | ✓ `Football`（在 `Ball (Object)` 之下，是球类；soccer 还是美式需抽样确认） | ✓ `Coffee cup`、`Mug`、`Wine glass`（无 plain `Cup`/`glass`） | ✓ `Table`、`Kitchen & dining room table`、`Coffee table` | ✗ boxable（图像级有 `Floor`；点级有 `Floor`、`Wood flooring`；均非 bbox） |
| **LVIS v1.0** | ✓ `basketball` | ✓ `soccer ball`；另有 `football/football American`（美式） | ✓ `cup`、`wineglass`、`glass`、`mug`、`teacup` | ✓ `dining table`、`kitchen table`、`coffee table`、`table` | ✗（thing-only，类表无 floor） |
| **Objects365** | ✓ `Basketball` | ✓ `Soccer`；另有 `American Football` | ✓ `Cup`、`Wine Glass` | ✓ `Dining Table`、`Coffee Table`、`Side Table` | ✗（类表无 floor） |
| **ADE20K（150 类）** | ✗（只有 `ball`） | ✗ | ✓ `glass`；✗ `cup`（150 类） | ✓ `table`、`coffee table` | ✓ `floor`（不细分木/瓷砖/混凝土） |
| **CLEVRER** | ✗ | ✗ | ✗ | ✗ | ✗（合成 sphere/cube/cylinder） |
| **Physion / Physion++** | ✗ | ✗ | ✗ | ✗ | ✗（合成几何体/布料/流体） |
| **Ego4D** | 无封闭类表，未核实 | 同左 | 同左 | 同左 | 同左（以 narrations 为主，需获许可后检索） |

**读法**：若目标只是“能认出球/杯/桌”，COCO 就够；若必须**分别**识别 `basketball` 与 `soccer_ball`，COCO 的 `sports ball` 不行，必须加 LVIS/Objects365，或自建合成/人工细标；若必须识别**不同材质地板**，只能靠 COCO-Stuff 的 `floor-*` 超类或自建标注/合成渲染——ADE20K 的单一 `floor` 不够。**`glass cup` 在多数数据集中并不是一个独立类**（`glass` 还可能是材质类），必须在项目自己的 taxonomy 里定义清楚。

### 2.4 逐项许可与事实核实

#### ① COCO 2017 + COCO-Stuff（★）

- **许可原文**（[COCO Terms of Use](https://cocodataset.org/dataset/termsofuse.htm)）：
  - “The annotations in this dataset along with this website belong to the COCO Consortium and are licensed under a Creative Commons Attribution 4.0 License.”
  - “The COCO Consortium does not own the copyright of the images. Use of the images must abide by the Flickr Terms of Use. The users of the images accept full responsibility...”
- **规模/标注**：COCO 2017 为 118K train + 5K val（+20K test-dev、20K test-challenge）；[COCO-Stuff README](https://github.com/nightrome/cocostuff) 写 164K COCO 2017 图、80 thing + 91 stuff + 1 unlabeled = 172 类；bbox/实例 mask/关键点/caption；COCO-Stuff 为逐像素 stuff+thing 语义图。COCO 论文 [arXiv:1405.0312](https://arxiv.org/abs/1405.0312) 的 2014 口径是 328K 图、2.5M 实例、91 类。
- **类表核实**：80 个检测类中有 `sports ball`、`cup`、`wine glass`、`dining table`、`bottle`，**没有** `basketball`、`soccer ball`、`football`、`floor`。COCO-Stuff [labels.txt](https://raw.githubusercontent.com/nightrome/cocostuff/master/labels.txt) 含 `floor-marble`(114)、`floor-other`(115)、`floor-stone`(116)、`floor-tile`(117)、`floor-wood`(118)、`carpet`(101)、`rug`(152)、`pavement`(140)、`playingfield`(145)、`grass`(124)。
- **获取**：官方直下、无注册；COCO-Stuff README 列出 train2017 18 GB、val2017 1 GB、annotations 241 MB、stuffthingmaps 659 MB。小规模起步只需要 val + 所需标注；train 可按 image_id 过滤后下载，不必整包。
- **注意**：COCO 没有提供像 Open Images 那样的逐图 license 字段保证；图像来自 Flickr，各图许可可能不同（含 NC）。**只把 annotations 的 CC BY 4.0 当作图像授权是不对的**。商用前要单独做图片权利核实。
- **角色**：主力 2D 基线与评测；COCO-Stuff 是 floor 材质超类来源（语义分割）；`sports ball` 只能当粗类。

#### ② LVIS v1.0（★ 官方原文；类表 ○）

- **许可原文**（[LVIS 官网](https://www.lvisdataset.org/) 的 License 段经页面源码核实）：
  - “The LVIS annotations along with this website are licensed under a Creative Commons Attribution 4.0 License. All LVIS dataset images come from the COCO dataset; please see http://cocodataset.org/#termsofuse for their terms of use.”
  - 即：标注 CC BY 4.0，图像仍走 COCO/Flickr 条款。
- **规模**：[LVIS API README](https://github.com/lvis-dataset/lvis-api) 写 v1.0 标注了 159,623 张图（100K train / 20K val / 20K test-dev / 20K test-challenge）；1,203 个 entry-level 类、约 200 万实例 mask（官网/Ultralytics 口径）。
- **类表核实**（[lvis.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/lvis.yaml)）：`basketball`(61)、`soccer ball`(979)、`football/football American`(465)、`cup`(343)、`wineglass`(1189)、`glass/glass drink container/drinking glass`(497)、`mug`(707)、`teacup`(1067)、`dining table`(366)、`kitchen table`(609)、`coffee table`(284)、`table`(1049)；**类表无 floor**。
- **获取**：LVIS 标注（官网/API）+ COCO 2017 图像；无需注册。Ultralytics 的打包下载约 20.7 GB（含 COCO train+val 图），同样可以按 image_id 取子集。
- **注意**：① 长尾分布——很多类只有极少训练样本；用前先统计 `basketball`/`soccer ball`/`glass` 的实例数（本次未为省流量下载大标注）。② LVIS 复用 COCO 图像但划分不同，**与 COCO train/val 混用时要按 image_id 查重**，否则可能评估泄漏。③ 只有 2D mask/bbox，无 3D/物理参数/动作。
- **角色**：**唯一同时覆盖 basketball、soccer ball、cup/wineglass/glass、dining table 且许可相对清晰的常用检测/分割集**；拿它做细类和玻璃杯 slice 最省事；floor 从别处来。

#### ③ Open Images V7（★ 官方 facts 页；类表 ○）

- **许可原文**（[Description](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) §Licenses）：
  - “The annotations are licensed by Google LLC under CC BY 4.0 license. The images are listed as having a CC BY 2.0 license.”
  - “**Note:** while we tried to identify images that are licensed under a Creative Commons Attribution license, we make no representations or warranties regarding the license status of each image and you should verify the license for each image yourself.”
- **规模**（官方 [index](https://storage.googleapis.com/openimages/web/index.html) / facts / [download_v7](https://storage.googleapis.com/openimages/web/download_v7.html)）：约 9.18M 图（9,178,275），其中 1.9M 图有密集标注；15,851,536 个 bbox / 600 类；2,785,498 个实例分割 mask / 350 类；20,638 个图像级类；5,827 个点级类；v7 发布于 2022-10。
- **类表核实**（[oidv7-class-descriptions-boxable.csv](https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv)，600 行）：有 `Football`、`Ball (Object)`、`Coffee cup`、`Mug`、`Wine glass`、`Table`、`Kitchen & dining room table`、`Coffee table`、`Bottle`；**没有 `Basketball`，没有 `Floor`，没有 plain `Cup`**。`Football` 在官方 600 类层次里位于 `Sports equipment > Ball (Object) > Football`（[hierarchy JSON](https://storage.googleapis.com/openimages/2018_04/bbox_labels_600_hierarchy.json) 按 MID 解析）——是“球”，不是运动项目。
- **图像级/点级补充**（[oidv7-class-descriptions.csv](https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions.csv)、[points csv](https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-points.csv)）：图像级类含 `Basketball (Ball)`、`Floor`；点级类含 `Floor`、`Wood flooring`（但没有 `Basketball (Ball)` 的球类点类）；这些**只有 presence/稀疏点，不能直接当 bbox 监督**。
- **获取**：CVDF 镜像 / downloader 按 class 过滤下载；无注册；图像元数据 CSV 含 `License` 字段，可作为逐图核对入口。数据很大，先取子集。
- **角色**：大规模、类别杂、带属性（occlusion/truncated）与逐图许可信息；适合提高 detector 的泛化、扩充 cup/table/ball 负面样本。但**不可能靠它单独训练 basketball 检测**（没有该类 bbox）；floor 也不要用它做 bbox。

#### ④ ADE20K（★ 官方 terms；类表 ○）

- **许可原文**（[Terms of Use](https://ade20k.csail.mit.edu/terms/)）：
  - 图像：只对“non-commercial research and/or educational purposes”提供，须在官网填表申请；MIT 不持有图像版权、不保证；若为商业机构，雇主也受条款约束；可随时终止访问。
  - “This website, image annotations and the software provided belongs to MIT CSAIL and is licensed under a Creative Commons BSD-3 License Agreement.”（链接指向 BSD-3-Clause）。
- **规模**：官网写 training 25,574 张、validation 2,000 张；150 类语义解析 benchmark（另有 parts/instance 标注）。[ade20k.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/ade20k.yaml) 的 150 类含 `floor`(3)、`table`(15)、`coffee table`(64)、`glass`(147)、`bottle`(98)、`ball`(119)；**没有 `basketball`、没有 `cup`**（`basket` 是篮子，不是篮球）。
- **注意**：**图像非商业**，与 COCO/Open Images 的商用可能不同；如果项目是公司内商业研发，不能直接用它，需向 MIT CSAIL 申请或换 COCO-Stuff/自渲染。ADE20K 的 `floor` 是单一类，**不提供木/瓷砖/混凝土材质**；材质地板要靠 COCO-Stuff 或自建标注。
- **角色**：语义分割基线（floor/table/glass），室内场景理解；不用于检测 bbox 主训练。

#### ⑤ Objects365（★ 官方下载页；规模 ○）

- **许可原文**（[Download](https://www.objects365.org/download.html)）：
  - “The Objects365 dataset is available for the **academic purpose only**.”
  - 标注/网站 CC BY 4.0；图像：“The Objects365 Consortium does not own the copyright of the images... use of images must abide by the Flickr Terms of Use... **You will NOT distribute the above images.**”
  - 下载需在 BAAI 平台注册（`data.baai.ac.cn/details/Objects365_2020`）。
- **规模**：ICCV 2019 论文 [PDF](https://openaccess.thecvf.com/content_ICCV_2019/papers/Shao_Objects365_A_Large-Scale_High-Quality_Dataset_for_Object_Detection_ICCV_2019_paper.pdf) 摘要：365 类、600K+ 训练图、10M+ 高质量框；[Ultralytics Objects365 文档](https://docs.ultralytics.com/datasets/detect/objects365/) 写 2020 版 1,742,289 训练 + 80,000 验证，下载/解压约需 712 GB。
- **类表核实**（[Objects365.yaml](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/Objects365.yaml)）：`Basketball`(177)、`Soccer`(118)、`American Football`(206)、`Cup`(10)、`Wine Glass`(35)、`Dining Table`(98)、`Coffee Table`(167)、`Side Table`(168)、`Carpet`(60)；**无 floor**。
- **注意**：“标注 CC BY 4.0”与“academic purpose only / 不得分发图像”同时存在，**保守按研究用途处理**；商用或再分发前需要向数据方确认。体量巨大，不适合本任务全量下载；若用，仅取相关类子集并保留注册/下载记录。
- **角色**：若确认学术用途可接受，是比 LVIS 更大的细类来源/检测预训练补充；否则用 LVIS + 自渲染替代。

#### ⑥ Ego4D（★ 官方 Start Here / FHO / Privacy）

- **许可/获取**：官方 [Start Here](https://ego4d-data.org/docs/start-here/) 明确：获取数据或任何标注**必须先审阅并接受 license agreement**，在 [Lab22](https://lab22.ai) 签署；批准并收到 AWS 凭证约需 48 小时，凭证 14 天过期，应下载到本地（不要长期从 AWS 读）；可个人或机构签署。**本次未登录、未审阅完整协议文本，故不把它归为 CC/开放商用许可；使用前必须读协议。**
- **规模/标注**：官网写 3,600+ 小时、926 位佩戴者、74 地点、9 国；[TPAMI 2025 摘要](https://www.computer.org/csdl/journal/tp/2025/11/10611736/1YTJvDcduIE)写 3,670 小时、931 位（口径略有差异）；primary 约 7.1 TB，整个数据集 30+ TB。任务包括 Episodic Memory、Forecasting、**Hands & Objects**、AV Diarization、Social；[FHO](https://ego4d-data.org/docs/benchmarks/hands-and-objects/) 在 pre / PNR / post 三个关键时刻标注手、工具、物体的 2D bbox、state change 类型、动词与名词；不是通用物体检测类表，也没有 ENTIA 的 3D 状态。
- **隐私**：官方 [Privacy and Ethics](https://ego4d-data.org/docs/privacy/)：采集需知情同意或在公共场合对脸/PII 模糊化；**612 小时**是参与者同意不模糊的；发现脱敏不足要联系 privacy@ego4d-data.org。这表明“公开视频”也绝不是“无隐私风险”。
- **角色**：获得许可后，用作**真实 ego 视频定性/域迁移**、检验检测/跟踪在自然场景的失败模式；不是平衡的 5 类检测训练集，更不是 state GT。

#### ⑦ CLEVRER（★ 官方 README）

- **许可**：[官方 README](https://data.csail.mit.edu/clevrer/README.txt)：“Our dataset is under the **CC0**.”
- **规模/标注**：20,000 段合成视频（train 0–9999、val 10000–14999、test 15000–19999），每段 5 秒、128 帧、480×320；annotations 含 object static properties（color/material/shape）、逐帧 motion trajectory（`location`、`orientation`、`velocity`、`angular_velocity`、`inside_camera_view`）、`collision`（object_ids/frame_id/location）、四类 QA（descriptive/explanatory/predictive/counterfactual）；另有 [Object Masks and Attributes](https://clevrer.csail.mit.edu/) 的 derender proposals。
- **是否目标类**：只有 sphere/cube/cylinder 等简单形状、颜色与 rubber/metal 材质；**无 basketball/soccer/glass/table/floor**。`location/orientation` 的坐标维度与单位 README 未写清（本次未下载样本，标 △）。
- **角色**：本批公开数据中**最接近“逐帧状态 + 碰撞事件”监督**的来源，可用于物理事件/碰撞推理与表示预训练；但合成、简单形状、无质量/摩擦/恢复数值，**不能当 ENTIA 的实体状态真值**；若要用，需先转换并核实坐标系/时间基/字段。

#### ⑧ Physion / Physion++（★ 论文许可声明；规模 ○）

- **许可**：Physion 论文（[arXiv:2106.08261](https://arxiv.org/abs/2106.08261) Appendix A.9.6）明确数据集与关联代码 **MIT**；Physion++ 论文补充材料写“All products created as part of this project are shared under the MIT license.”。Physion++ 项目页页脚是 Nerfies 模板的“网站 CC BY-SA 4.0”声明，**不能据此推断数据许可**；以数据/论文声明为准，具体文件仍请再核对。
- **Physion**：8 个场景（support/roll/link/drop/dominoes/contain/collide/drape）；项目页/README：每场景 2,000 train + 150 test（≈17,200 段），另有 1,000 readout/场景；`PhysionTest-Complete`（380 GB）的 HDF5 含深度、法线、光流、分割以及“physical states of objects at each time step”等元数据；`PhysionTest-Core` 270 MB。任务标签是 OCP：两个物体未来是否接触的二元预测。
- **Physion++**：9 场景 × 4 类机械属性（mass、friction、elasticity、deformability）；每属性 2,000 train trials（无 OCP 标签）、192 readout、192 test；是**评估 latent property 推断**的 benchmark，不是逐对象状态数据集；数据包含 `[id].seg.mp4`、`.map.png` 等。
- **是否目标类**：无（合成物体/布料/流体；非真实篮球/玻璃杯/餐桌/地板）。
- **角色**：可作为“物理推理/接触预测”的外部辅助评测，或借其 OCP 任务设计小规模评估；**不建议**拿它当 5 类检测或 ENTIA 状态监督。

### 2.5 次级候选 / 被筛掉的来源（仍值得知道为什么）

| 来源 | 关键事实（核实） | 为什么不做主候选 / 怎么用 |
|---|---|---|
| [Something-Something V2](https://www.qualcomm.com/developer/software/something-something-v-2-dataset) | 官方 JSON-LD 写 **220,847** 条 labeled clips；[HF 卡](https://huggingface.co/datasets/HuggingFaceM4/something_something_v2) 列 174 个动作标签（0–173），每段一个 action caption；license 标 `other`；[Qualcomm Data License Agreement – Research Use](https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/jester_something_something_exercise_research_license_final_qti_28jul2022.pdf) ★ 原文：Research Use = **non-profit research** 的内部处理；“excludes any Commercial Use”；不得发布/分发/转授/超出必要复制，**也不得与第三方数据合并**（第 3 条 (iv)） | 只有 clip 级动作标签、无 bbox/mask、无状态；Research Use 自定义协议（非 CC）。不要拿它做目标检测；若已接受协议，可做视频动作/表示预训练或定性分析，但不要与 COCO 等第三方数据合并（按该协议保守理解） |
| [Kinetics](https://github.com/cvdfoundation/kinetics-dataset) 400/600/700 | CVDF README：最多约 650,000 条 YouTube 视频 URL；400/600/700 类；每条约 10 s、一个动作类；CVDF 托管 400 与 700-2020 视频；标注常被标 CC BY 4.0；**但** [Google DeepMind TAPNet README](https://github.com/google-deepmind/tapnet) 明确：“Kinetics videos are publicly available on YouTube, but subject to their own individual licenses.” | 视频是第三方 YouTube 内容，YouTube ToS 禁止未授权下载，链接会失效；动作标签不能用于目标检测/状态。**不推荐作为数据源**；只可作研究灵感/在正式许可下使用 |
| [IntPhys 2](https://github.com/facebookresearch/IntPhys2) | 1,012 main + 344 held-out + 60 debug 视频；4 个直觉物理原则（permanence/immutability/spatio-temporal continuity/solidity）；**CC BY-NC 4.0，且仅限 evaluation 用途**；HuggingFace 可下 | 许可仅限评测，非训练；无目标类；无状态监督；不适用于训练/生成式用途 |
| [Kubric](https://github.com/google-research/kubric) | PyBullet+Blender 的合成多物体视频生成器；mask、depth、optical flow 等；代码 **Apache-2.0**；有 MOVi 等数据集 | 是生成器不是现成目标类数据；若不用/不会用 MuJoCo 渲染可作替代，资产/纹理许可需另查；本项目已有 MuJoCo，优先级低于自己渲染 |
| [Objectron](https://github.com/google-research-datasets/Objectron) | 15K 视频、4M+ 图；9 类（bikes/books/bottles/cameras/cereal boxes/chairs/cups/laptops/shoes）；3D 定向 bbox（pos/orientation/dimensions）、相机 pose、点云、平面；**C-UDA-1.0**；raw 1.9 TB，总 4.4 TB | 无篮球/桌/地板；只有 `cups` 可作玻璃杯/3D 位姿可行性参考；C-UDA 不是 CC。**值得借鉴其多视角 3D 标注方案**，但非本任务主数据 |
| HuggingFace 社区数据集 / 镜像 | 2026-12-20 用 HF API 搜 `basketball`：`UniqueData/basketball_tracking` 为 **cc-by-nc-nd-4.0**，`BestWJH/VRU_Basketball` 为 cc-by-4.0；`keremberke/football-object-detection`、`0xkanazawa/soccer-player-ball-detection` **没有 license 元数据**；HF 上很多是 Roboflow/社区重传 | **license 标签只是上传者自填**，不等于已核实图像权利；来源不明、标签/去重质量不明。不要直接当证据；若用，先追到原始数据集/作者和 license，并检查图像来源与类别定义 |
| Roboflow Universe / 百度图片 / Google Images | 各项目/图片许可不同；平台聚合不转移版权；大量图片转载自未知来源 | **不能作为合规数据源**；除非逐图有明确许可/自有；适合找灵感，不适合进训练集 |
| YouTube 视频 / 字幕 / 截图 | 见 §3 | **不抓、不存帧、不用于训练/再发布**，除非有明确书面许可或官方下载按钮/字幕授权 |

---

## 3. “随手从网上找 / 抓 YouTube”的风险（为什么不行）

### 3.1 平台条款：YouTube ToS 直接禁止未授权下载与自动抓取

[YouTube Terms of Service（2023-06-01 生效）](https://www.youtube.com/t/terms?hl=en) 的原文要点：

- “You may view or listen to Content for your **personal, non-commercial use**. You may also show YouTube videos through the embeddable YouTube player.”
- 禁止行为第 1 条：“**access, reproduce, download, distribute, transmit, broadcast, display, sell, license, alter, modify or otherwise use any part of the Service or any Content** except: (a) as expressly authorized by the Service; or (b) with prior written permission from YouTube and, if applicable, the respective rights holders.”
- 第 3 条禁止 “access the Service using any automated means (such as robots, botnets or scrapers)”（除公共搜索引擎按 robots.txt 或 YouTube 书面许可）。
- 第 4 条禁止 “collect or harvest any information that might identify a person (for example, usernames or faces), unless permitted by that person...”。
- 用户内容许可：“You retain ownership rights in your Content”；给其他用户的许可“only as enabled by a feature of the Service... does not grant any rights or permissions for a user to make use of your Content independent of the Service.”

**含义**：即使视频公开可看，**下载保存、批量抓取、抽帧做数据集、再分发、用于商业训练**都不属于“观看/嵌入”的许可；YouTube ToS 与上传者版权是两层独立限制。用 yt-dlp 之类绕过平台限制去下载，也与 ToS 冲突。

### 3.2 著作权：三条容易混淆的事

1. **“标注 CC BY 4.0”只覆盖标注**：Kinetics 的标注/排行榜常被标注 CC BY 4.0，但 [TAPNet README](https://github.com/google-deepmind/tapnet) 说其 YouTube 视频“subject to their own individual licenses”；COCO/Open Images/LVIS 也同样——annotations 的许可不等于图像许可。
2. **“公开可获取 / 学术研究”不是自动的合理使用**：合理使用（fair use / fair dealing）是**逐案抗辩**，不是许可证；使用目的、比例、市场影响都要看，不同法域规则不同。研究用途可能降低风险，但不等于可以公开再分发图片/视频或商用。
3. **数据集里的图片许可可能混合**：COCO 来自 Flickr（可能含 CC BY-NC 甚至保留所有权利）；Open Images 的“images listed as CC BY 2.0”带明确免责声明；Objects365 禁止再分发图像；ADE20K 仅非商业。**只下载标注**不能绕开图片权利，因为最终仍得看图片。

### 3.3 隐私与个人信息

- 视频/图片里有**可识别人脸、儿童、家庭内景、车牌、住址、声音、健康/位置信息**。这些独立于版权：即使图像许可证允许，个人信息处理仍可能受同意/告知/最小化等要求约束（如 GDPR/PIPL 等，取决于司法辖区与用途）。
- Ego4D 的做法可作为正面例子：知情同意 + 公共场景脱敏 + 612 小时同意不模糊；还提供隐私问题上报渠道。反过来说，**随手抓的网图/短视频往往没有任何 consent 或脱敏记录**。
- 即使做“物体感知”，也不应把人物身份、可识别信息、敏感场景带进训练/发布；建议优先选择无人物或已脱敏的子集，对人物做模糊，制定删除/申诉流程，并在数据卡记录。
- **不要**从 YouTube 抓包含人脸/车牌/儿童的内容；不要用“只在内部用”说服自己——内部存储、处理、模型发布仍需合规评估。

### 3.4 可执行的合规规则（建议写进项目数据卡）

**允许/优先**：
- 官方开放许可数据集（CC0/MIT/CC BY）按条款使用，保存许可快照、URL、核对日期、署名、修改说明；
- 自有拍摄（取得同意、脱敏）或纯合成/渲染数据；
- 许可清晰的图片/视频（如 CC BY 2.0 且逐图核实），保留逐项证据；
- 对 NC 数据只做非商业研究，且不对外分发原数据；机构/商业用途先确认。

**禁止/避免**：
- 从 YouTube、百度图片、Google Images、小红书、B站等“随便搜随便下”；用爬虫/截屏；
- 把 Kinetics 等“YouTube URL 清单”当视频许可；
- 未核查就把 HuggingFace/Roboflow 社区集的 license 标签当权属证明；
- 公开重传 COCO/Objects365/Ego4D/Something-Something 原图或原视频（或大段裁剪）；
- 把 NC/研究专用/需签协议的数据混入对外发布物；
- 删除署名、附加额外限制（CC BY 4.0 要求 attribution + license link + indicate changes）。

**一个最低成本的数据台账字段**：`source, dataset, version, URL, license(snapshot/date), split, n_images, attribution, allowed_use, downloader/hash, person/PII audit, notes`。

---

## 4. 关键差距：这些数据集没有 ENTIA 需要的“状态真值”

### 4.1 字段对照

| ENTIA 字段/能力 | COCO/Open Images/LVIS/Objects365/ADE20K | Ego4D | CLEVRER | Physion / Physion++ |
|---|---|---|---|---|
| 语义 class | ✓（2D/语义） | narrations / state change（无统一类表） | shape/color/material（合成） | 合成物/布料/流体 |
| 2D bbox / mask | ✓ | 部分：FHO 关键时刻手/物 2D box | mask + 物体属性 | seg/masks（Core/Complete） |
| 逐实体 3D `pos/quat` | ✗ | ✗ | 逐帧 `location`/`orientation`（维度/坐标系未核实） | `PhysionTest-Complete` HDF5 有逐帧物理状态（字段未核实） |
| 逐实体 `linvel/angvel` | ✗ | ✗ | 有 `velocity`/`angular_velocity` | HDF5 状态（未核实） |
| 质量/摩擦/恢复/阻尼 | ✗ | ✗ | 仅 material 类别（rubber/metal），无数值 μ/e/mass | Physion++ 测 latent mass/friction/elasticity/deformability，但不是 ENTIA 的 per-instance 参数表 |
| pair 级 contact | ✗（bbox 重叠≠接触） | “object state change”（语义事件，不是几何接触） | ✓ `collision`（object_ids/frame_id/location） | ✓ OCP 二值“未来是否接触”（事件级） |
| 6 维 action（外力/力矩） | ✗ | ✗ | ✗ | ✗ |
| 相机/标定/时间基 | ✗（静态图无；视频一般无标定） | 第一人称；无通用标定 | 合成固定场景（未核实） | 合成（未核实） |
| 目标 5 类 | 部分（见 §2.3） | 不适用/待查 | ✗ | ✗ |

**结论**：**唯一同时给出“逐帧状态 + 碰撞”的是 CLEVRER（合成、简单几何体、CC0）**；Physion/++ 有部分状态/属性与接触事件（也是合成）；真实图像数据集基本只有 2D 框/掩码/动作/事件标签。它们都**不能替代** ENTIA 的自由刚体 MuJoCo 轨迹，也不能给真实 5 类的质量/摩擦/接触/action 监督。

### 4.2 为什么“YOLO 检测出来 → 喂 ENTIA”不成立

按 [YOLO_TO_ENTIA.md](../YOLO_TO_ENTIA.md) §1–§4 的完整分析，至少断在四处：

1. **输入契约断**：ENTIA 要 36-D/实体 + glob + mask；**没有 class 槽位**；没有 depth、quat、half、linvel、angvel、material，不能只靠 2D 框补。
2. **几何断**：单目 2D 框给的是视锥，不是 3D 位置；需要深度/多视图/3D 重建/已知模板。即使有 mask，也不自动有 metric 3D。
3. **物理断**：mass/friction/restitution/damping 绝不是 bbox 函数；class→先验是分布（task-5），不是逐实例真值；接触需要 3D 几何 SAT/距离，bbox 重叠无效；被动视频没有 action。
4. **数据/监督断**：现有 v11 语料没有 class/图像/相机；要 class 必须扩 schema 或做独立 class prior；要状态监督必须有 3D 真值源。

**因此合法角色只有“前端/辅助/评测”**：训练 YOLO 做检测/分割；用 mask/跟踪做 representation/tracking 预训练；用真实视频做定性 domain transfer 与失败分析；用 CLEVRER/Physion++ 做物理推理 benchmark。**不能让 2D 检测器输出宣称成 3D 状态，更不能把 2D 框当作 ENTIA 的输入特征直接送进网络。**

### 4.3 玻璃杯、镜面与不同材质地板：额外的现实困难

**玻璃杯 / 透明杯**
- 标签不统一：COCO 只有 `cup`/`wine glass`；LVIS 有 `glass`/`wineglass`/`cup`；ADE20K 的 `glass` 是饮用玻璃器皿；Open Images 有 `Wine glass`/`Coffee cup`/`Mug`。“玻璃杯”不是一个跨数据集统一的类。**先定义 taxonomy**：`glass_cup`（透明水杯）、`wineglass`、`cup`（陶瓷/纸杯）、`mug` 是否分开。
- 视觉难点：透明/半透明导致轮廓与背景对比低、折射/高光/反射，bbox 边界含糊、mask 不稳定；背景图案会“透过来”，镜面反射会产生假实例；玻璃杯常高度对称、单个深度值不连续（普通 depth 传感器对玻璃/镜面常不可靠——需实测，不宜假设）。
- 对检测/分割的建议：单独建 glass slice；合成数据显式加入透明材质、玻璃窗/镜面地板、反射干扰；真实集至少覆盖室内桌椅、水槽、餐厅等场景；**同时报 box AP、mask AP、边界 IoU/Boundary F1**；做 `cup↔glass↔wine glass↔bottle` 混淆矩阵；不要用一个总体 mAP 掩盖玻璃失败。
- 对物理：杯子是空心/凹体，而 ENTIA 的 `shape` 只有 4 种 primitive（box/sphere/cylinder/capsule），玻璃杯只能近似成 cylinder；玻璃“破碎”不在当前物理模型里；摩擦/恢复系数需 class 先验 + 交互辨识，透明外观并不能给这些数值。**不要因为“YOLO 认出玻璃杯”就说解决了物理属性。**

**镜面 / 反光地板**
- 镜面反射会产生重复实例、polygon 自遮挡、mask 泄漏；语义/实例分割需把“反射像”和真实物体分开（很多数据集没有反射标注，模型会混淆）。
- 评测时加“有镜面/金属/玻璃反射”的分层（若真实数据没有足够样本，则用合成）；这类样本上模型性能下降要单独报告。

**不同材质地板**
- ADE20K 的 150 类只有 `floor`；COCO-Stuff 才有 `floor-wood`/`floor-tile`/`floor-stone`/`floor-marble`/`floor-other` + `carpet`/`rug`/`pavement`/`grass`；Open Images/Objects365/LVIS 的 box 标注没有 floor 类。
- 所以“不同材质地板”的监督要么用 COCO-Stuff 的 stuff 掩码（许可 OK，标注 CC BY 4.0），要么**自建标注/合成**；ADE20K 只能做通用 floor，不可直接当材质分类。建议评测按 `wood / tile / stone-marble / carpet-rug / grass / other` 分层报 IoU，并明确每类样本量。地板也是“stuff + 透视 + 大面积纹理”任务，bbox 检测不是合适指标。

---

## 5. 最省力合法路线（建议直接照此排期）

### 5.1 推荐路线（从便宜到贵；先不碰大文件）

```
Step 0（0.5 天，只读写/元数据） 定 taxonomy + 许可台账
  - 五类：basketball, soccer_ball, glass_cup, cup, dining_table；floor_wood/tile/stone-marble/carpet-rug/grass
  - 记录每数据源许可证、图片 rights 说明、是否需注册/签署、归属/引用。
  - 冻结 eval split（真实 held-out）+ 合成 seed；不混 COCO train 与 eval。
Step 1（1 天，1–2 GB 下载） COCO 2017 + COCO-Stuff 基线
  - 先取 COCO val2017 + annotations（~1.2 GB），做 5 类/粗类的 sanity + 预训练 YOLO 推理；
  - COCO-Stuff stuffthingmaps（659 MB）或按需子集，生成 floor/材质 stuff 掩码；
  - 用 COCO 预训练 YOLO 权重（注意 Ultralytics 仓库为 AGPL-3.0，见下）先跑通，再决定是否小规模微调。
Step 2（核心增量） 自渲染 MuJoCo 感知数据集
  - 五类资产（篮球、足球、玻璃杯、餐桌、桌面/地板材质），每种 class 有随机外观；
  - 随机相机/光照/背景/遮挡/数量/位置/材质/视角/运动模糊；同时输出 2D bbox、实例/语义 mask、深度（可选）、3D 真值；
  - 玻璃/镜面/地板材质作为单独 domain 切分；class-conditioned 的物理参数可以从 task-5 的 priors 来，但**不要把先验当成每个实例的真值**；
  - 目标是“可评测、可复现”，不做大而全：pilot 建议 5 类合计几千张即可先验证。
Step 3（可选，按类需求） 细类真实标注补充
  - LVIS v1.0 标注（+ COCO 图）拿 basketball / soccer ball / cup / wineglass / glass / dining table；
  - 若“academic purpose only”可接受，再考虑 Objects365 的 Basketball / Soccer / Cup / Dining Table（仅子集，不下载 712 GB）；
  - Open Images V7 可用于扩大表/杯/Football 球类与负样本；注意无 basketball/floor bbox。
Step 4（评测） 真实 held-out + 定性域迁移
  - 定量：COCO val2017 / LVIS val 中目标类的 held-out 子集；按材质/玻璃/遮挡/尺度分层；
  - 定性：如需真实视频，只从已签协议的 Ego4D 取少量；或用自己拍摄/许可清楚的小视频。**不从 YouTube 抓。**
  - 可选辅助：CLEVRER/Physion++ 跑物理推理 benchmark（只作外部参照）。
Step 5（只有在目标确实是“接 ENTIA”时才做） 3D 状态前端
  - 检测→分割/跟踪→深度/多视图/3D pose & size→速度→几何接触→拼 36-D；
  - 用 2D/3D 合成渲染的 GT 验证状态误差（见 §5.2）；不要直接拿 2D 框喂 ENTIA。
```

**为什么不是“下载一个大数据集就完事”**：
- 做一个能分篮球/足球、能分玻璃杯、能理解地板材质、还能真实泛化的检测器，**单个公开集都不够**；
- 自渲染的边际成本最低、风险最低、可给 3D 标签；
- 真实数据只做“外部有效性”的检查，避免自欺欺人。

**关于 YOLO 权重许可的提醒**：Ultralytics 的 `ultralytics` 仓库代码是 **AGPL-3.0**（[LICENSE](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)，已读）；如果把派生模型/服务对外分发，AGPL 义务（尤其网络服务）需要法务确认，或使用有商业许可的版本/其他检测器。**这是软件许可，与数据集许可独立**，不在本报告的数据表里混算。

### 5.2 最小验证与指标（含用户点名的五类与材质地板）

先说明：**2D 感知验证**和**3D 状态验证**必须分开做，不能用一个 mAP 冒充物理能力。以下门槛是建议值，用于“预先写死”的 Go/No-go；可按算力调整，但不要事后改。

#### A. 2D 感知 pilot（成本最低；先做这个）

- **数据**：
  - 真实 eval：COCO val2017 中 `sports ball`、`cup`、`wine glass`、`dining table` + COCO-Stuff val 的 `floor-*` 子集（注意每类样本数，先计数）；
  - 合成 train：MuJoCo 渲染的 5 类真实语义资产（篮球/足球/玻璃杯/餐桌/材质地板）、随机域；初版每类 ≥500–1,000 实例；把玻璃/镜面/瓷砖/木/地毯/混凝土分层；
  - 可选真实细类：LVIS val 的 `basketball`/`soccer ball`/`cup`/`wineglass`/`glass`/`dining table` 子集（需先查 sample count）。
- **对比**：`COCO 预训练零样本` vs `COCO 微调` vs `合成-only` vs `COCO+合成` vs `COCO+合成+LVIS`（若用）。
- **指标**：
  - 检测：per-class AP50 / AP50:95、AR；报告 `basketball`、`soccer_ball`、`glass_cup`、`cup`、`dining_table` 分列；混淆矩阵重点看 cup/glass/wine glass/bottle。
  - 分割：mask AP、boundary IoU / Boundary F1（玻璃杯重点）；floor：按 `wood / tile / stone-marble / carpet-rug / grass / other` 报 mIoU + 边界 IoU + 每类像素数。
  - 分层：透明/反光、遮挡、尺度、光照、合成 vs 真实；报告每层样本量与置信区间。
  - 误差分析：把误检分为透明轮廓/反射/背景纹理/类别混淆/尺度；每类给失败样例数。
- **建议 Go（pilot；可按资源校准）**：
  - 真实 held-out 上 5 类宏平均 AP50 ≥ 0.50（basketball/soccer ball/dining table ≥ 0.50）；玻璃杯 AP50 可以单列门槛（建议 ≥0.40 且报告 mask 边界指标）；
  - floor 材质宏平均 mIoU ≥ 0.60（如果达不到，至少说明材质不可行、退回单一 floor + 深度/材质先验）；
  - 合成→真实不出现“只在合成有效”：真实 held-out 至少覆盖到 COCO 预训练基线，并能解释每一类的提升/下降。
  - 如果做不到，就诚实结论“2D 还没过关，不进入 3D/ENTIA 集成”。
- **注意**：COCO 的 `sports ball` 是粗类，不能直接用它训练“篮球 vs 足球”二分类；要单独看 LVIS/Objects365/自渲染/人工补标。合成渲染的外观不能太“MuJoCo 味”（纯色 primitive + 无纹理），否则现实泛化会差；这是 pilot 要验证的。

#### B. 3D 状态前端验证（只有 A 过关才做）

- **GT 来源**：自渲染 MuJoCo 留出 seed/相机（已知 pos/quat/vel/角速度/尺寸/质量等），或带真值的自制多视角拍摄；**从图像估计**，与 GT 对比。
- **指标**：每实体 `pos` RMS (cm)、`linvel` RMS (m/s)、`quat`/朝向误差（度）、尺寸误差、track ID 误差、contact F1（用 3D 几何现算）；分玻璃/镜面/遮挡/运动分层。
- **建议门槛**（与 [NEXT_STAGE.md](../NEXT_STAGE.md) §8.1 对齐）：`pos RMS ≲ 1 cm`、`linvel RMS ≲ 0.05 m/s`；把估计的初态（其余用 GT static）接进 ENTIA，**h60 相对 GT 基线恶化 ≤1 cm 且 ≤10%**；接触 F1 不能明显低于阈值。
- **边界**：即使通过，也只是“3D 状态前端可行”；mass/friction/restitution/contact/action 仍需 class prior + 交互辨识，不能宣称由 YOLO 解决。

#### C. 物理/事件辅助评测（可选，不是必过）

- 在 CLEVRER 上做 collision/轨迹预测/QA 的小规模辅助评测（只当外部 benchmark）；
- 在 Physion++ 上跑接触预测（OCP）；记录 chance-level 与模型表现；
- 若要把这些结果写进论文/报告，必须注明是**合成 benchmark**，不能当作真实 5 类/真实 ENTIA 指标。

### 5.3 如果一定要“真实图像的 3D 状态监督”

那已经不是“找个图集”了，需要单独立项：

1. **3D 真值获取**：多视角标定 + 6D 位姿/尺寸标注（Objectron 是同类方案，9 类、C-UDA-1.0、1.9 TB raw / 4.4 TB；无篮球/桌/地板），或动作捕捉/深度传感（但玻璃、镜面会失败）；或自建可控场景拍摄 + 标定板/结构光。
2. **逐帧跟踪与速度**：需要一致 ID、遮挡处理、相机位姿；2D 差分不是速度真值。
3. **物理参数**：mass 可称重；μ/e/damping 必须做受控交互实验或系统辨识；摩擦是 object-floor 的 pair 属性，不是单个物体的属性（与 task-5 结论一致）。
4. **action**：如果要从真实视频标注外力/力矩，需要实验设计；被动视频基本无法给出。
5. **接触**：需要 3D 几何/接触传感；2D bbox 重叠会错得离谱。
6. **成本**：远高于“COCO + 自渲染”；建议只对极少量场景（玻璃杯、餐桌、篮球）做验证，不要指望 open image/video 直接送真值。

**结论**：对当前阶段，真实 3D 状态监督**不做**；用合成/自建小规模验证即可。但“合成→真实”的结论只能用真实 held-out 感知指标支撑，不能只凭合成 mAP。

### 5.4 不建议/不要做的实现（负面清单）

- ❌ 用 yt-dlp/爬虫下载 YouTube 视频、抽帧、做训练；即使只是“研究”也不满足 ToS（且版权/隐私风险）。
- ❌ 用百度图片/Google Images/小红书截图当数据集。
- ❌ 把 Kinetics 的 URL 清单当成视频许可；把 Something-Something 的 Research Use 数据与 COCO 等第三方数据合并（该协议对 combine 有限制）。
- ❌ 下载 COCO train 18 GB、Objects365 712 GB、Ego4D 7 TB 全量；先用 subset/val。
- ❌ 把 COCO `sports ball` 当 `basketball`/`soccer ball` 真值；把 Open Images `Football` 当“足球”不加核验就混用。
- ❌ 把 ADE20K/Objects365/Ego4D 用于不符合其许可/协议的用途（商业、再分发）。
- ❌ 把 2D YOLO 输出直接填进 ENTIA 或宣称“已解决物理属性”；把 CLEVRER/Physion++ 当作真实 5 类状态真值。
- ❌ 把 class 先验当逐实例 ground truth；把 `bbox 重叠`当 contact；把 3DGS/NeRF 好看当 metric 3D 真值。

---

## 6. 尚待核对（不要当成已定论）

1. **Kinetics 的正式许可**：旧 DeepMind 页面当前重定向到首页；本次没有拿到 2026 可访问的官方 license 页面原文。多方二手资料称 CC BY 4.0，但 DeepMind 自己的 TAPNet README 明确说视频“subject to their own individual licenses”。**在拿到书面澄清前，不把它当开放数据源**（△）。
2. **Ego4D 协议全文**：本次只读了 Start Here/FHO/Privacy，没有登录 Lab22 审阅完整 license；其是否允许商业/再分发/派生模型发布、是否限制用途，需要实际签署前读原文（△）。
3. **每类实例数**：本次只核实“类别在官方类表中存在”，**没有下载大标注统计 per-class 图片/实例数**；LVIS 长尾、Open Images 类别频率、Objects365 子集大小需下载标注后再统计（△）。
4. **Open Images `Football` 具体指 soccer 还是 American football**：已确认它在 `Ball (Object)` 下、是球类；需抽检图像/描述或使用 Google Knowledge Graph MID 对应关系核实（△）。
5. **CLEVRER 的轨迹坐标维度/单位/相机模型**：README 只给字段名；本次未下载视频/标注；若要转 ENTIA，必须核实 3D 坐标、单位、时间步（△）。
6. **Physion/Physion++ 的逐帧状态 HDF5 字段、坐标系与许可**：README 说 `PhysionTest-Complete` 含“physical states”；本次未下载（380 GB），不能确认其字段能否映射 ENTIA；Physion++ 的 MIT 声明来自论文补充材料（★），网页模板是 CC BY-SA（需按具体文件核对）。
7. **商用/地区法**：本报告不是法律意见；如果要在公司产品/对外服务中使用，需法务对每个数据源和用途做最终确认（尤其是 COCO/Flickr 图像、ADE20K、Objects365、Kinetics、HF 社区集）。

---

## 7. 给下一步的最小行动建议（按顺序）

1. **今天/明天就能做**：拿 COCO val2017 + annotations（约 1.2 GB，**本报告没有下载**）先跑 COCO 预训练 YOLO 的零样本检查；统计 `sports ball/cup/wine glass/dining table` 的样本数；确认 `basketball`/`soccer_ball` 在 LVIS 中的样本数（仅读标注元数据也可）。
2. **同时**：列出要用到 5 类的 taxonomy 与 source→class 映射表（尤其 cup/glass/wine glass；floor 材质），并与 task-5 的 class→物理参数 priors 对齐；创建 `.json`/台账，明确“先验分布 ≠ 真值”。
3. **建最小 MuJoCo 渲染 pilot**：用现有 MuJoCo 场景/资产扩展相机渲染与材质；渲染 5 类 + 不同地板；先 1,000–3,000 图验证 YOLO 管线（mask/box 从 simulator 直接取）。若工程量大，可先只做三类：篮球、玻璃杯、餐桌 + 三种地板。
4. **做 A. 2D pilot**，按 §5.2 报 per-class / per-material / glass-slice 指标；把 Go/No-go 先写进实验记录，再跑。
5. **A 过关后再做 B（3D 状态前端）**；不要跳过 A 直接讲“接 ENTIA”。
6. **真实视频**：只在获得 Ego4D（或自有拍摄）许可后取少量做定性；`Ego4D` 不需要全量、也不要放大为训练集。**YouTube/网图一律不抓。**

---

## 附录 A：本次核查产物（`_scratch/video_data_probe/`）

全部是小文件（总计约 1.26 MB），未下载图像/视频；报告数据均来自这些文件或下方 URL（报告内 54 条 URL 中，53 条于 2026-12-20 做了可达性复测并返回 <400；`lab22.ai` 仅作入口链接、未直接抓取）：

| 文件 | 用途 |
|---|---|
| `oi_v7_boxable_classes.csv` | Open Images V7 600 boxable 类名（12 KB）；确认无 Basketball/Floor，有 Football/Coffee cup/Mug/Wine glass/Table |
| `oi_imagelabel_classes.csv` | Open Images 图像级类名（20,932 行）；确认 `Basketball (Ball)`/`Floor` 只在更广词表 |
| `oi_point_classes.csv` | Open Images 点级类名（5,828 行）；确认 `Floor`/`Wood flooring` 等 stuff 点类，非 bbox |
| `oi_boxable_hierarchy.json` + `inspect_oi_paths.py` | 用 MID 解析 `Football` 的层级：`Sports equipment > Ball (Object) > Football` |
| `lvis.yaml` | LVIS 1,203 类列表（官方标注名的 Ultralytics 配置）；确认 basketball/soccer ball/cup/wineglass/glass/dining table，且无 floor |
| `objects365.yaml` | Objects365 365 类列表；确认 Basketball/Soccer/Cup/Dining Table 等，且无 floor |
| `ade20k.yaml` | ADE20K 150 类列表；确认 floor/table/glass，且无 basketball/cup |
| `ssv2_license.pdf`、`ssv2_license.txt` | Qualcomm Something-Something V2 的 Research Use 许可原文 + 文本抽取；确认 non-commercial/internal/no redistribution |
| `coco_80_labels.txt` | COCO 80 类名对照（含 sports ball/cup/wine glass/dining table） |

**方法说明**：只对官方网页/官方 README/官方类表做阅读和解析；下载量以 MB 计；未触发任何大数据下载、未训练、未修改 `vwmodel/`。抽查的类表是完整文件（不是截断），但“类存在”≠“类实例多/质量好”，后者待实际下载标注后统计。

---

## 附录 B：关键 URL 索引

**数据集/许可（主）**
- COCO 官网：<https://cocodataset.org/> · Terms：<https://cocodataset.org/dataset/termsofuse.htm> · 论文：<https://arxiv.org/abs/1405.0312>
- COCO-Stuff：<https://github.com/nightrome/cocostuff> · labels：<https://raw.githubusercontent.com/nightrome/cocostuff/master/labels.txt>
- Open Images：<https://storage.googleapis.com/openimages/web/index.html> · facts/licenses：<https://storage.googleapis.com/openimages/web/factsfigures_v7.html> · 下载：<https://storage.googleapis.com/openimages/web/download_v7.html> · 600 类：<https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions-boxable.csv> · hierarchy：<https://storage.googleapis.com/openimages/2018_04/bbox_labels_600_hierarchy.json>
- LVIS：<https://www.lvisdataset.org/> · API：<https://github.com/lvis-dataset/lvis-api> · 类表：<https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/lvis.yaml>
- Objects365：<https://www.objects365.org/> · 许可/下载：<https://www.objects365.org/download.html> · 论文：<https://openaccess.thecvf.com/content_ICCV_2019/papers/Shao_Objects365_A_Large-Scale_High-Quality_Dataset_for_Object_Detection_ICCV_2019_paper.pdf> · 类表：<https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/Objects365.yaml> · 文档：<https://docs.ultralytics.com/datasets/detect/objects365/>
- ADE20K：<https://ade20k.csail.mit.edu/> · Terms：<https://ade20k.csail.mit.edu/terms/> · 类表：<https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/ade20k.yaml>
- Ego4D：<https://ego4d-data.org/docs/> · Start Here：<https://ego4d-data.org/docs/start-here/> · FHO：<https://ego4d-data.org/docs/benchmarks/hands-and-objects/> · Privacy：<https://ego4d-data.org/docs/privacy/> · 论文：<https://arxiv.org/abs/2110.07058>
- CLEVRER：<https://clevrer.csail.mit.edu/> · README/CC0：<https://data.csail.mit.edu/clevrer/README.txt> · 论文：<https://arxiv.org/abs/1910.01442>
- Physion：<https://physion-benchmark.github.io/> · 代码/数据：<https://github.com/cogtoolslab/physics-benchmarking-neurips2021> · 论文：<https://arxiv.org/abs/2106.08261>
- Physion++：<https://dingmyu.github.io/physion_v2/> · 论文：<https://arxiv.org/abs/2306.15668> · 补充材料（MIT 声明）：<https://papers.nips.cc/paper_files/paper/2023/file/d3e8011c912e651ab2a76e7935a1e464-Supplemental-Datasets_and_Benchmarks.pdf>

**次级来源**
- Something-Something V2：<https://www.qualcomm.com/developer/software/something-something-v-2-dataset> · 许可 PDF：<https://www.qualcomm.com/content/dam/qcomm-martech/dm-assets/documents/jester_something_something_exercise_research_license_final_qti_28jul2022.pdf> · HF 卡（174 类）：<https://huggingface.co/datasets/HuggingFaceM4/something_something_v2>
- Kinetics：<https://github.com/cvdfoundation/kinetics-dataset> · TAPNet 说明（视频各自许可）：<https://github.com/google-deepmind/tapnet> · 论文：<https://arxiv.org/abs/1705.06950>
- IntPhys 2：<https://github.com/facebookresearch/IntPhys2> · 数据：<https://huggingface.co/datasets/facebook/IntPhys2>
- Kubric：<https://github.com/google-research/kubric> · LICENSE：<https://github.com/google-research/kubric/blob/main/LICENSE>
- Objectron：<https://github.com/google-research-datasets/Objectron>
- YouTube ToS：<https://www.youtube.com/t/terms?hl=en>
- Ultralytics（YOLO）AGPL-3.0：<https://github.com/ultralytics/ultralytics/blob/main/LICENSE>
- HuggingFace 数据集搜索 API（本次快照）：<https://huggingface.co/api/datasets?search=basketball>

**本地关联**
- [YOLO_TO_ENTIA.md](../YOLO_TO_ENTIA.md)（任务 4：contract、感知前端与误差预算）
- [DATA_SOURCES_2026-12-20.md](DATA_SOURCES_2026-12-20.md)（任务 3：MuJoCo 轨迹数据、v11 现状）
- [NEXT_STAGE.md](../NEXT_STAGE.md) §8（验收口径与当前下一步）
