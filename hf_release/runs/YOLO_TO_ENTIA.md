# YOLO → ENTIA：YOLO 能解决“物理属性问题”吗？

> task-4 · 2026-12-20 · **只读分析**
>
> 范围：只读 `vwmodel/`、`data/`、`runs/` 的现有产物；只写 `_scratch/` 和本文件。
> **没有修改任何生产代码，没有训练任何模型，没有下载大文件。**
> 复现脚本与数值在 `_scratch/yolo_*`，证据索引见 §7。

## 0. 结论摘要

**不。YOLO 只能做“认出是什么、在 2D 图像哪里”的感知前端；它不是物理属性求解器，
也不能单独把检测结果喂给 ENTIA。**

1. YOLO 的原生输出是 `class`、`confidence`、2D `bbox`；分割 mask、2D OBB、人体关键点
   是可选任务头，仍在 2D 像素域。它不输出 3D 位置、四元数、半尺寸、线/角速度、质量、
   摩擦、恢复系数、阻尼、接触或 action。
2. ENTIA 当前契约（schema v1.1）是**数值状态**：每实体
   `static 15 + pos 3 + rot6(quat) 6 + linvel 3 + angvel 3 + action 6 = 36 维`，
   再加 `glob 7` 与 mask。**没有 class 字段**。训练语料 94,534 集 / 185 shards / 17 族 /
   4 形状，只有 MuJoCo 状态；**没有图像、相机、深度、点云或语义类别**。
3. 类别能给的只是**先验**：形状/尺寸/type 倾向、典型质量/摩擦/恢复系数范围（还要外部
   数据标定）。同类别不同实例的差异、阻尼、接触、action、当前实例的 mass/μ/e 都不能
   从 class 读出；这些要靠 3D 几何、跟踪、交互辨识或传感器。
4. 现实路线必须是：**检测 → 分割/跟踪 →（深度 / 多视图）3D 位姿与尺寸 → 跟踪求速度
   → class 先验（可选）+ 交互物理参数辨识 → 几何接触 → 组装原 36-D 契约**。
   仅 class + 2D bbox 连合法输入都拼不出来：单目 2D 框只给一条视锥，不给深度、朝向、
   速度、物理参数或 action。
5. 本地只读误差探针（初始帧扰动，**不是 YOLO 实验**）：1 cm 初始位置误差使 h6 从
   0.345→1.39 cm；0.1 m/s 初始速度误差使 h60 从 10.64→12.14 cm；mass×2 在 scatter
   族上 11.38→13.68 cm。视觉状态估计误差会直接吃掉当前约 10.64/13.45 cm 的 h60 余量；
   类别先验级的参数误差平均较小，但在有外力/特定族上并不小。

> 一句话：**YOLO 负责“看见”，不负责“物理”。把 class 当先验可以，把 class 当物理属性
> 的答案不行。**

---

## 1. 以代码为准：ENTIA 到底吃什么、输出什么

### 1.1 输入契约（schema 1.1）

`vwmodel/schema.py:28-47` 是唯一真源：`STATIC_DIM=15`、`DYN_DIM=13`、`GLOB_DIM=7`、
`ACTION_DIM=6`、`MAX_ENTITIES=32`。当前模型每步的输入是
（`vwmodel/models/world_model.py:59-86`）：

```
static(15) + pos(3) + rot6(quat)(6) + linvel(3) + angvel(3) + action(6) = 36 维 / 实体
+ glob(7) + entity_mask / time_mask
```

`entity_in.0.weight` 在 `runs/loop/best_v12/ckpt_final.pt` 中的形状就是 `[128, 36]`，与
上式一致（单一真源，不是推测）。`quat` 是 wxyz，模型内部转成 6D 旋转（旋转矩阵前两列）
再进 MLP。模型是 set transformer，对实体置换等变；实体顺序没有语义，32 只是 padding 上限。

**static 的 15 维切片**（`schema.py:39-47, 100-121`）：

| idx | 字段 | 编码（以 v1.1 为准） | MuJoCo 里的真值来源 | 12 个 shard 抽样实况（53,477 有效实体） |
|---:|---|---|---|---|
| 0 | log mass | `log1p(mass)/log1p(20)`，mass∈[0.1, 20] | `EntitySpec.mass`（density×volume） | 动态体 0.10–7.93 kg，p50 0.56 / p99 4.03 |
| 1 | friction | clip 到 [0,1] | geom `friction`；MuJoCo 组合取 `max(f1,f2)` | 0.0001–0.9999，p50 0.41 |
| 2 | restitution | `e/0.95`，clip 到 [0,0.95] | `restitution`；后端用子步内显式法向冲量实现 | 0–0.855，p50 0.095 |
| 3 | lin_damp | `lin_damp/0.5` | `EntitySpec.lin_damp` | **抽样全为 0** |
| 4 | ang_damp | `ang_damp/0.5` | `EntitySpec.ang_damp` | **抽样全为 0** |
| 5:8 | type one-hot | dynamic / static / kinematic | `EntitySpec.etype` | dynamic 42,585；static 10,892；**kinematic 0** |
| 8:11 | half extents | `half/16`，单位 m | geom half xyz | 动态体约 0.035–0.35 m |
| 11:15 | shape one-hot | box / sphere / cylinder / capsule | `EntitySpec.shape` | 动态：box 50.8%、sphere 24.2%、cylinder 16.8%、capsule 8.3% |

其中只有 **type（3 类）与 shape（4 类）是两个离散类别型输入**。
**shape one-hot 是几何基元类别，不是“语义物体类别”**；设计文档写明加它是因为
“同样 bbox 的球和方盒动力学完全不同，仅凭 bbox 无法反推惯性张量”
（`VWModel 设计实现方案.md:51`）。

**其余输入**（每步）：

| 通道 | 形状 | 语义 / 来源 |
|---|---|---|
| `pos` | [B,N,3] | 世界系位置（m）；MuJoCo `data.xpos`（body 原点，即几何中心） |
| `quat` | [B,N,4] | wxyz，body→world；MuJoCo `data.xquat` |
| `linvel` | [B,N,3] | **世界系**线速度（m/s）；实测与 `d pos/dt` 一致（§1.4） |
| `angvel` | [B,N,3] | **体坐标系**角速度（rad/s）；实测与 `Rᵀ ω_world` 一致（§1.4） |
| `action` | [B,N,6] | 每 60 Hz 帧的 `[Fx,Fy,Fz,Tx,Ty,Tz]`；`xfrc_applied`，力在世界系；生成器只写 xyz 力，**torque 全为 0** |
| `glob` | [B,7] | `gravity/9.81`(3)、`dt*60`(1)、`use_gravity`、`phase=(t+1)/T`、`n_frac=n/32` |
| `entity_mask` | [B,N] | 有效实体；`time_mask` 每帧有效 |

输出（`world_model.py:102-155`）：网络只预测 `dv`、`dw`，由解析积分器更新
`pos/quat/linvel/angvel`；另有成对 `contact_logit [B,N,N]`（`contact_head`）。
**当前最佳配置 `action_prior=False, gravity_prior=False, use_geom=False`**
（`ckpt["cfg"]`），即这些物理先验项目前都没开，靠网络自己从上述 36 维学。

### 1.2 数据里有什么、没有什么（本报告实测）

`data/shards_v11/manifest.json`（29.5 MB）实测：

- `schema_version: "1.1"`，`n_episodes: 94534`，185 个 shard，`n_max: 32`；
- **17 个场景族**：stack, scatter, pile, ramp, domino, billiards, bowling, gap, collision,
  avalanche, freefall, table, furniture, counterfactual, shelf, stairs, ledge
  （README §9 写的“15 族”是旧数字，以 manifest 为准）；
- `n_ent` 3–29（中位 9）；60 Hz、128 帧；`backend` 全 `mujoco`，`action_mode` 全 `force`；
- shard 数组键只有
  `pos, quat, linvel, angvel, action, static, glob, entity_mask, time_mask`；
- raw episode 键只有
  `static, pos, quat, linvel, angvel, action, glob, mask, meta_json`；`meta_json` 字段是
  `family, seed, n_ent, action_mode, backend, fps, substeps, iterations, contact_tol,
  pair_id, variant, schema_version`；
- 在 manifest 全文里检索 `class` / `category` / `camera` / `image` / `depth` / `point` /
  `splat`：**都是 0 次**；
- `family` 是**整段场景的布局族**（例如 furniture 里同时有桌子和若干 box），不是逐实体
  语义类名；**没有逐物体 class / instance name / material 字段**；
- 全库约 94,534 集；Frozen 基准只覆盖 6 族（collision/freefall/pile/ramp/scatter/stack），
  独立审计集覆盖 17 族 × 6 集。

**action 的实际分布**（frozen 72 上统计）：只有 collision / stack / scatter 三个族有非零
动作（12/12 集）；freefall / ramp / pile 全为 0。全部 1,769,472 个 action 分量里只有
618 个绝对值 >0.5；**torque 通道全 0**。也就是说“action”是稀疏的外部推力，不是可随时
观测到的密集机器人动作。

**contact 不是存储的输入**。raw 的 MuJoCo 后端算过接触矩阵，但 `Trajectory` 没有这个
字段、`pack()` 也不打包它；训练时 `contact_targets()`（`vwmodel/train/engine.py:25-44`）
**从 t+1 帧的 pos/quat/half/shape 现算**几何接触标签（`contact_label.contact_batch_shaped`，
0.02 m 容差、OBB SAT + 球/圆柱/胶囊核心线段近似）。所以：

- contact 是**监督目标** + 模型的一个**输出头**；
- 它**不进入** `forward()` 的输入；
- “YOLO 给 contact” 既非输入通道，也不能由 2D bbox 重叠代替——训练标签是 3D 几何的。

另有采样事实：**所有抽样 shard 的 lin_damp / ang_damp 都是 0**；schema 允许 0/0.1/0.5，
但当前语料没有阻尼。在“当前数据域”里做 damping 类别先验没有意义。

### 1.3 评测口径与当前基线

- **h6 / h24 / h60 / h120 = 第 6 / 24 / 60 / 120 个 60 Hz 物理帧** = 0.1 / 0.4 / 1.0 / 2.0 s；
  当前最佳 stride=2：**30 次前向 = 1 s**，60 次前向 = 2 s。
- 冻结 72 集 × 3 窗口 `[0,4,7]`，horizon=120，`model_stride=2, metric_stride=2`：
  **h6 0.345 / h24 2.481 / h60 10.636 / h120 22.968 cm**。
- 独立审计集 102 集（17 族 × 6，排除 frozen）：
  **h6 0.491 / h24 3.432 / h60 13.453 / h120 30.304 cm**。
- 两者口径相同（同偶数帧网格）。审计比 frozen 差～25%，不能只报 10.64。
- 本报告的扰动探针**逐 episode 先算均值再平均**，基线精确复现
  `0.345 / 2.481 / 10.636 / 22.968`（`_scratch/bench_check.json` 亦由官方
  `tools/bench_fast.py` 重跑得到）。

### 1.4 两个容易被忽略的接口细节（前端必须对齐）

1. **速度坐标系不对称**：`_scratch/check_vel_frames.py` 在
   `data/raw_v11/ep_avalanche_15055816.npz` 上用有限差分对照：
   `linvel` 与**世界系** `dp/dt` 一致（中位误差 0.010 m/s；转成体坐标后误差 1.77 m/s）；
   `angvel` 与**体坐标系** `Rᵀ ω_world` 一致（中位误差 0.32 rad/s；世界系误差 31.8 rad/s）。
   这和 MuJoCo free joint 的 `qvel` 约定一致：线速度 global、角速度 local。视觉前端若输出
   世界系角速度，**必须先 `Rᵀ` 转到体坐标**，否则差一个随姿态变化的旋转。
2. **`quat` 是 wxyz；模型用 rot6，不是 3 维欧拉角**。由于球/圆柱/胶囊有旋转对称性，
   四元数表示在这些轴上不可辨识（见 §3.2）。

---

## 2. YOLO 输出合同 vs ENTIA 输入：逐项对照

### 2.1 YOLO 到底给什么

- **检测**：每个实例 `class id / 类别名`（默认 COCO 80 类）、`confidence`、2D `bbox`
  （`xyxy` 或 `xywh`，单位像素）。这是 YOLO 的主输出 [R1][R2]。
- **可选头**：实例 mask（segment）、2D 旋转框 OBB（像素域）、人体 17 关键点（pose）、
  整图类别（classify）；Ultralytics 文档把 detect/segment/semantic/depth/classify/pose/OBB
  列为 7 种任务 [R1]。即使加 depth 头，得到的也是单目深度图，不是 3D 位姿/速度/物理参数。
- **典型字段**（Ultralytics `Results`，版本间略有差异）：`boxes.xyxy` / `boxes.xywh`
  （原图像素坐标）、`boxes.conf`、`boxes.cls`（类 id，用 `names` 映射类名）；可选的
  `masks.data`（N×H×W）、`keypoints.xy`（人体每实例 K×2）、`obb.xywhr`（2D 旋转框）、
  classify 的 `probs`。**全部都不是 3D 量。**
- **开放词汇**：YOLO-World 用文本 prompt 给任意类名 [R3]；SAM/SAM2 给类别无关的 mask
  [R4]；Depth Anything 给相对深度 [R5]。这些可以补前端，但**没有任何一个输出质量、摩擦、
  恢复系数或接触**。
- **COCO 的 80 类**是“人/车/常见物体”的检测类别，不是物理/材质类别；COCO 标注里没有
  mass / friction / restitution（只有 bbox / masks / keypoints）。COCO 的标注以 CC BY 4.0
  发布，图片来自 Flickr、版权属各原作者 [R2]。

### 2.2 逐项对照表

“YOLO 直出”一列问的是：把 YOLO 的结果直接映射到 ENTIA 该字段，行不行。
“现实来源”是若要接上，需要哪一段额外管线。

| ENTIA 需要 | YOLO 直出？ | 现实来源 / 做法 | 主要误差与陷阱 |
|---|---|---|---|
| 语义 **class**（**schema 无此字段**） | 能（class id/name + conf） | 只是外部先验的 key：`class → (shape, size, mass, μ, e)` 分布 | 没有字段可放；同 class 不同物理实例；类别空间与训练无关；COCO 无物理标注 |
| `pos` (3) | **否** | mask + 深度反投影（需内参）；多视角三角化/BA；点云配准/注册；3DGS/NeRF 表面；CAD 位姿（FoundationPose [R7]） | 单目尺度/深度歧义；bbox 中心 ≠ 物体中心/质心；遮挡、截断；深度噪声随距离增长；相机外参误差 |
| `quat` (4,wxyz) | **否** | 点云/深度拟合 OBB 或形状轴；CAD 模型配准；FoundationPose | 2D bbox 不提供 yaw；球无朝向、圆柱/胶囊只有轴；对称导致 turn 不可辨识；流形上的角度误差 |
| `half` (3) | **否**（最多类别先验） | mask+depth/多视角点云做 box/sphere/cylinder/capsule 拟合；CAD；类别先验 | 遮挡面缺失导致尺寸欠定；2D bbox 只是投影，不是 3D 尺寸；形状/尺寸误差直接改变接触几何 |
| `linvel` (3，世界系) | **否** | 3D 轨迹跟踪 + 平滑（Kalman/RTS、Savitzky–Golay、多帧拟合）后求导 | **裸差分放大噪声**：1 cm 位置误差 → 60 Hz 中心差分约 0.42 m/s 速度噪声（见 §3.3）；遮挡/换 ID |
| `angvel` (3，**体坐标**) | **否** | 姿态序列求导：`ω_body = Rᵀ ω_world` | 旋转对称使自转不可辨识；差分噪声；**坐标系必须转**（§1.4） |
| `mass` | **否** | 类别/尺寸/密度先验（目录 `item_weight`、尺寸 [R9]）；**交互辨识**（已知力推 → F=ma；机器人探测） | 同类别实例差异大；目录重量常是包装/运输重量；无外力时 F 与 m 不可分；当前数据多数族没有 action |
| `friction` | **否** | 材料/类别先验 + 接触实验（斜面、拖动、推）；滑移/摩擦辨识 | 摩擦是接触对/表面状态相关，不是物体常量；本项目 MuJoCo 组合律取 `max(f1,f2)`；只有滑动时才可辨识 |
| `restitution` | **否** | 落球/碰撞实验测入射-出射法向速度；材料先验 | 本项目用子步显式法向冲量参数化，非严格物理 e；速度相关、受地面/接触影响 |
| `lin_damp` / `ang_damp` | **否** | 自由衰减轨迹/交互辨识；当前数据域默认 0 | 抽样语料全 0，类别先验没有信息；换域要重标定 |
| `type` (dynamic/static/kinematic) | **否**（可由类别+场景先验猜） | 语义分割/场景图：floor/wall/table→static，可移动物体→dynamic；运动检测 | 训练数据 kinematic=0；地面/桌/墙在数据里都是大 box；类别≠type |
| `shape` one-hot (4) | **否**（可由类别先验） | 点云/深度拟合 4 种基元；CAD；类别→形状先验 | 当前分布只有 box/sphere/cylinder/capsule；同 bbox 的球与盒动力学不同；分布外形状无槽位 |
| `contact`（输出/监督，**非输入**） | **否** | 用估计的 pos/quat/half/shape 走训练同款几何 SAT/近距离函数（2 cm 容差）生成；接触传感器 | 2D bbox 重叠 ≠ 3D 接触；深度/尺寸误差会凭空造/漏接触；标签不是存好的 |
| `action` (6，力+力矩) | **否** | 控制器/执行器日志、力传感器、已知施力；无日志只能设 0 或当未知 | 视频不能分辨 F 与 m；需与 60 Hz 逐帧对齐；本项目只用到 xyz 力、torque 全 0；只有 3/6 frozen 族有 action |
| `glob` (7) | **否** | 采集配置：重力、dt、use_gravity、phase、n_frac | 固定域参数；`G_DT=dt*60` 随 stride 变（stride2 → 2） |
| mask / 实体槽位 | 检测/跟踪给 | NMS + 跟踪 + 3D 关联；`MAX_ENTITIES=32` | 遮挡、漏检、重复框、ID switch；训练 n_ent 3–29 |

### 2.3 类别先验：能做什么、为什么不是“解决”

**能做的（先验，而非测量）**：

- 缩窄形状/尺寸搜索空间：瓶→圆柱/胶囊、球→sphere、书→box；帮单目定 scale、帮点云拟合选基元；
- 给 `type` 倾向：地面/墙/桌→static，可移动物体→dynamic；
- 给 `mass / friction / restitution` 的**类别典型范围**：如从 ABO 这类目录数据的
  `item_weight / item_dimensions / material` 起步 [R9]，再拿密度/工程表构造分布；
- 作为**交互辨识的初值/先验/正则**（MAP、贝叶斯更新），缩小欠定问题的搜索范围；
- 给“该类别大概该多重/多滑/多弹”的分布和不确定度，供下游保守决策。

**不能做的**：

- 同类别、不同实例的真实差异：一个 0.3 kg 的空瓶 vs 装满水的同款瓶，class 相同；
  新鞋 vs 旧鞋的摩擦不同；一个球充气/没充气的恢复系数不同；
- `damping`、`contact`、`action` 与当前实例的精确 `mass/μ/e`；
- 在没有力/滑动/碰撞观测时把 `F=ma` 的比值拆成 `F` 和 `m`（二者同比例缩放不可辨识）；
- 保证到新材质、新类别、新地面、新光照上成立——类别先验是**外部统计**，不是从当前场景测出来的；
- 绕过 ENTIA 的接口：就算把 class 先验映射成了 15 维 static，**class 本身目前仍进不了网络**；
- 替代 3D 状态估计：类别不告诉你此刻 `pos/quat/linvel`。

**当前语料甚至不支持“class→物理”学习**：`scenes.py:44-69` 的 `_body()` 里，mass 是
`10**uniform(-0.6,0.7)`、friction 是 `uniform(0,1)`、restitution 是 `uniform(0,0.6)`，
**与 shape 独立随机采样**；语料又没有 class 标签。想验证“class 先验能帮物理”，
必须**新生成一份 class-conditioned 的数据**（见 §5）。

**为什么不是“解决”**：识别（识别“它叫瓶子”）是**分类**问题；物理属性是**反问题/系统
辨识**问题。二者可以相连（class→prior），但“解决了识别”不等于“解决了物理属性”：
information 不在 YOLO 输出里（无深度/无尺度/无速度/无权值），而且同一类别到物理参数是
一对多映射。真正可验证的“解决”，需要逐实例的后验参数精度和端到端 rollout 精度（§5）。

---

## 3. 现实可落地的 YOLO 前端管线

### 3.1 总图

```text
RGB / RGB-D / multi-view video + 相机内参外参 +（可选）CAD + action 日志
        │
 (1) 检测：YOLO（闭集，微调）/ YOLO-World（开放词汇）
        └─► class, confidence, 2D bbox
 (2) 实例分割 & 跟踪：YOLO-seg / SAM2 mask + ByteTrack/BoT-SORT（或 3D 关联）
        └─► instance mask, track ID, 跨帧对应
 (3) Metric 3D：mask + depth + 内参→点云；多视角三角化/TSDF；3DGS 表面；CAD
        └─► 每帧每实例点云/轮廓
 (4) 位姿/形状拟合：box/sphere/cylinder/capsule primitive fit，或 FoundationPose(CAD)
        └─► pos(3), quat(wxyz), half(3), shape∈{4种}, type
 (5) 平滑 + 求导：轨迹平滑/多帧拟合 → linvel(世界系)、angvel(Rᵀω_world→体坐标)
 (6) 物理参数：class/size 先验 p(θ|class) + 交互辨识（推/滑/落）
        └─► mass, friction, restitution（damping 默认 0）
 (7) 接触标签：用估计的 pos/quat/half/shape 走训练同款几何 SAT（2 cm 容差）
        └─► contact target / 评测用；不是 ENTIA 输入通道
 (8) action：执行器/力传感器日志（世界系、60 Hz、逐实体对齐）；没有就设 0 或标 unknown
 (9) 组装：static(15) / pos(3) / quat(4) / linvel(3) / angvel(3) / action(6) / glob(7) / mask
        └─► WorldModel.rollout(scene, actions, steps=30)   # stride2: 30 步 = 1 s
```

### 3.2 每一步的现实选项与误差

**(1) 标定/同步**：内参 K、外参 T_world_cam（多视图需 bundle adjustment）；时间戳对齐；
`world` 系原点/朝向/重力方向必须与训练一致（训练数据 z 向上，g=(0,0,-9.81)）。
相机外参/时间错位会让 3D 误差系统性偏移，比 YOLO 的框误差更致命。

**(2) 检测**：闭集用微调 YOLO；未知类别可上 YOLO-World prompt（或类别无关 mask 兜底）。
保留 confidence 作为不确定度；类别名不可映射到训练语义时不要硬塞。指标不是只看 mAP，
还要看**逐物体 class 正确率与置信度校准**（类别错会直接把先验给错）。

**(3) 分割 + 跟踪**：YOLO-seg 或 SAM2（提示框/点）；ByteTrack / BoT-SORT 给 2D track ID；
遮挡后重连。训练数据是逐帧全状态、实体身份永久，而真实视频会漏检/换 ID——需要 3D
关联和保留/删除逻辑；当前 ENTIA 没有“物体出生/死亡”机制，对象数变化要重建场景。

**(4) 3D 位姿/尺寸**：

- **RGB-D**：mask→深度→反投影（用 K、外参）→世界点云→拟合基元。深度边缘/镜面/透明/
  遮挡会有空洞；深度噪声会直接影响 `pos` 与 `half`。
- **多视图**：≥2 个标定视角的 mask/轮廓/点做三角化 + bundle adjustment；比单目可靠，
  但需要同步/标定/视角覆盖。
- **3DGS / NeRF**（可选）：从多视角重建显式场景，可给新视角/深度/表面；**需要已知相机
  位姿**，动态物体需要 4DGS/逐帧重建；photometric loss 不保证 metric 几何/physics 正确。
  它只是几何/外观表示，不是状态估计器 [R6]。
- **单目**：Depth Anything 等的通用预训练权重给的是相对深度 [R5]（也有 metric fine-tune
  变体）；没有尺度锚点就不能当 metric 3D。
  可以靠 class 典型尺寸/已知物体尺寸/多视图，但必须明确是估计并带误差。
- **位姿 / 形状**：对 4 种基元做拟合（box→OBB/平面/边；sphere→最小二乘球心+半径；
  cylinder/capsule→轴搜索 + r/z 拟合）。有 CAD 的物体可以用 FoundationPose 做 6-DoF
  位姿（RGB-D，novel object 也需 CAD）[R7]；无 CAD 就只能用基元/学习拟合。
- **对称性**：sphere 的四元数无意义；cylinder/capsule 绕轴自转不可观测；这些轴上的
  quat 误差**不应**计入旋转误差，`angvel` 的轴向分量也不可辨识。拟合要输出“轴向+
  半径+长度”并选规范朝向（canonical quat）。

**(5) 速度**：不要对逐帧 3D 位置做裸差分。若逐帧位置误差 σ_p=1 cm、60 Hz，
中心差分 `(p_{t+1}-p_{t-1})/(2Δt)` 的噪声约 `√2·σ_p/(2Δt)` ≈ **0.42 m/s**；前向差分
≈0.85 m/s —— 比 0.05 m/s 的门槛大一个数量级。必须用多帧拟合/平滑（Savitzky–Golay、
Kalman/RTS，或其他运动先验），代价是延迟。**角速度同理**（1° 姿态噪声 @60 Hz →
~0.7 rad/s 的裸差分噪声），且最后要 `ω_body = Rᵀ ω_world`。遮挡帧不要用。

**(6) 物理参数**：

- **先验**：`θ0 = E[θ | class, geometry]`；质量可用目录重量/密度×体积/同类统计；
  μ/e 用材料/类别范围（宽区间）；不确定度显式记录。ABO 的 `item_weight` 是目录/运输
  重量，不是惯性质量 [R9]；类内方差可能比类间差更大。
- **交互辨识**：已知推力 `F` 下测加速度 `a`→`m = F/a`（用轨迹拟合）；斜面/拖拽/滑动
  测 μ；落体碰撞的入射/出射法向速度测 e；自由衰减测 damping。可用最小二乘/MAP/
  贝叶斯滤波把先验更新为实例后验。GradSim 等工作说明“从视频做 mass/friction/elasticity
  系统辨识”是一个需要可微仿真与动力学观测的研究问题，而不是检测器附带的输出 [R8]。
- **可辨识性**：没有力记录时 `F` 与 `m` 只以比值出现；没有滑动就辨识不了 μ；没有碰撞
  就辨识不了 e；速度/形变未建模时 μ/e 会有偏。**交互数据是必须的，不是可选的**。
- 本数据域里 **damping 全 0**；如果要声称“解决阻尼”，需要新数据。
- 当前语料的参数与 shape 独立采样，因此“class→physics 先验”在现存数据里无信号；
  想测它必须先造 class-conditioned 的语料（见 §5）。

**(7) 接触标签**：用估计的 `pos/quat/half/shape` 调训练同款函数
`contact_label.contact_batch_shaped`（2 cm 容差；box-box 精确 SAT，round 用核心线段）。
`contact` 是 ENTIA 的输出头与训练目标，**不是输入**；若你的前端想用“接触观测”，它只能是
评测/辅助标签。2D bbox 重叠、相邻像素、光流遮挡都不等于 3D 接触。

**(8) action**：必须有逐帧、逐实体、世界系的 `[F,T]`（本数据只有力 xyz 非零）。
来自控制器日志或力传感器；没有日志就只能是 0（若真无外力）或“未知”（不可假装）。
注意 stride=2 时模型只吃窗口内每 2 帧的 action（从窗口起点起算），对齐时不要错位。

**(9) 组装**：按 `schema.build_static` 填 15 维，`pos/quat/linvel/angvel` 填 13 维，
`action` 6 维，`glob` 7 维（重力/ dt / use_gravity / phase / n_frac），`entity_mask`；
实体顺序任意（set 模型置换等变）；N ≤ 32；`schema.activate("1.1")`。
当前最佳 stride=2：`steps=30` 对应 1 s（h60）；`steps=60` 对应 h120。

### 3.3 误差如何传到 h60：本地只读敏感度探针

**目的**：在真实 YOLO 渲染实验之前，先量“前端误差预算”。做法：在冻结 72 集 × 3 窗口
（horizon=120，stride=2，与官方完全同协议）的**初始帧**上，对动态实体加扰动；静态
参数改 `static`（mass/friction/restitution）。**GT 未来保持不变**，用当前最佳
`runs/loop/best_v12/ckpt_final.pt` 自由 rollout，再与 GT 比较 MPJPE。
**这是初始帧单次扰动，不是 YOLO，也不是逐帧误差**；数值全部可复现（§7）。

基线精确复现官方：`h6 0.345 / h24 2.481 / h60 10.636 / h120 22.968 cm`。

| 初始扰动（仅动态体；σ 为每轴/旋转向量） | h6 | h24 | h60 | h120 | Δh60 |
|---|---:|---:|---:|---:|---:|
| 无（baseline） | 0.345 | 2.481 | **10.636** | 22.968 | — |
| pos σ = 5 mm | 0.78 | 2.69 | 10.73 | 23.02 | +0.09 |
| pos σ = 1 cm | 1.39 | 3.09 | 10.97 | 23.17 | +0.33 |
| pos σ = 2 cm | 2.61 | 4.02 | 11.52 | 23.50 | +0.88 |
| pos σ = 5 cm | 6.22 | 7.09 | 13.71 | 25.22 | +3.07 |
| linvel σ = 0.05 m/s | 0.55 | 2.83 | 11.08 | 23.41 | +0.44 |
| linvel σ = 0.10 m/s | 0.89 | 3.60 | 12.14 | 24.69 | +1.50 |
| linvel σ = 0.20 m/s | 1.58 | 5.34 | 14.90 | 28.71 | +4.26 |
| quat σ = 5° | 0.35 | 2.49 | 10.66 | 23.05 | +0.02 |
| quat σ = 20° | 0.36 | 2.56 | 10.94 | 23.90 | +0.30 |
| quat σ = 45° | 0.43 | 2.86 | 11.97 | 26.26 | +1.33 |
| mass ×0.8 | 0.34 | 2.50 | 10.64 | 22.97 | ~0 |
| mass ×1.5 | 0.35 | 2.53 | 10.83 | 23.26 | +0.19 |
| mass ×2.0 | 0.37 | 2.68 | 11.21 | 23.81 | +0.57 |
| friction +0.10 | 0.34 | 2.50 | 10.74 | 23.08 | +0.10 |
| friction +0.20 | 0.35 | 2.53 | 10.91 | 23.36 | +0.27 |
| friction +0.30 | 0.35 | 2.59 | 11.11 | 23.70 | +0.47 |
| restitution ×1.5 | 0.35 | 2.49 | 10.65 | 23.08 | +0.01 |
| restitution ×2.0 | 0.36 | 2.50 | 10.68 | 23.21 | +0.04 |
| 组合“乐观”※ | 0.82 | 2.82 | 10.96 | 23.29 | +0.33 |
| 组合“现实”※ | 1.41 | 3.37 | 11.55 | 24.06 | +0.91 |
| 组合“悲观”※ | 2.69 | 4.75 | 13.33 | 26.25 | +2.70 |

※ 组合定义：乐观 = pos 0.5 cm + quat 2° + vel 0.03 m/s + mass×1.1 + friction+0.05 + rest×1.2；
现实 = 1 cm + 3° + 0.05 m/s + ×1.2 + 0.10 + ×1.3；悲观 = 2 cm + 5° + 0.10 m/s + ×1.5 + 0.20 + ×1.5。

**怎么读**：

- **初始位置误差直接进 h6**：h6 从 0.345→1.39 cm（1 cm 位置噪声，约 4×）；
  它主要不是 h60 的量级（+0.33 cm），但会让“短时更准”的卖点消失。
- **速度误差随时间累积**：0.1 m/s → h60 +1.50 cm，h120 +1.72 cm；0.2 m/s → h60 +4.26。
  这正好对应“差速分”的风险：逐帧 1 cm 位置噪声的裸差分是 ~0.4 m/s，必须先平滑。
- **四元数误差意外地温和**：20° 初始旋转只 +0.30 cm h60，45° 才 +1.33 cm。
  这说明在该 checkpoint/frozen 集上，初始朝向不是主要矛盾；**不能**因此说朝向不重要
  （对称歧义、接触序列、换域后可能变），但它不该排在第一优先。
- **类别先验级别的参数误差**：mass×1.5–2 平均 +0.19–0.57 cm，friction+0.2–0.3
  +0.27–0.47 cm，restitution 基本无感（×2 只 +0.04 cm）。**均值掩盖了族差异**：
  mass×2 在 scatter 上 11.38→13.68 cm（+2.30）、stack 3.24→4.15 cm（+0.91）、
  collision 6.73→6.91 cm；freefall/ramp/pile 几乎不变（它们没有 action）。这符合
  “mass 只有在外力 F 下才起作用，restitution 被 MuJoCo 的冲量修正弱化”的机制。
- **组合“现实”已经把 h60 推到 11.55（+0.91 cm，+8.6%）**——与 stride-2 相对基线
  的 −6.1% 改进同量级。也就是说，**感知/参数误差只要到“看起来还不错”的量级，就能
  吃掉模型改进的全部收益**。组合“悲观”是 13.33 cm（+25%），已和独立审计的 13.45
  同一量级。

**按族 h60（同样初始帧扰动）**：

| 条件 | collision | freefall | pile | ramp | scatter | stack |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 6.73 | 16.54 | 17.53 | 8.40 | 11.38 | 3.24 |
| pos σ=1 cm | 6.95 | 16.69 | 17.85 | 8.48 | 11.60 | 3.95 |
| vel σ=0.10 | 8.06 | 17.39 | 19.61 | 10.05 | 12.23 | 5.59 |
| mass×2.0 | 6.91 | 16.56 | 17.56 | 8.40 | **13.68** | **4.15** |
| friction +0.30 | 6.97 | 16.42 | 17.73 | 9.01 | 12.49 | 4.04 |
| restitution ×2.0 | 7.01 | 16.31 | 17.45 | 8.40 | 11.64 | 3.24 |
| 组合“现实” | 7.50 | 16.96 | 18.53 | 9.06 | 12.36 | 5.11 |

**探针的边界（必须一起引用）**：只动初始帧（不是每步重估）；只改动态体、均匀同向误差；
只测 MPJPE，不测接触 F1；只用 frozen 72（6 族）；只用当前一个 checkpoint；
`mass/friction/restitution` 是整体缩放不是按类先验；**没有经过图像/YOLO**。
它给的是**误差预算/量级**，不是“YOLO 前端可达精度”的声明。

### 3.4 常见但不成立的捷径

- “2D bbox 面积 × 类别密度 = 质量”：投影面积随距离/朝向/遮挡变，深度未知时尺度都定不了；
- “类别 → 材质表 → 摩擦/恢复系数当真值”：这是先验分布，不是实例测量值；
- “bbox 重叠 → contact”：训练 contact 是 3D 几何 SAT；bbox 重叠没有深度，错得离谱；
- “3DGS 重建好看 → 几何/物理就是对的”：photometric loss 不保证 metric 几何/物理；
- “SAM mask → 物体实例 → 可以直接给 ENTIA”：mask 只是像素区域，不含 3D/速度/参数；
- “单目 depth 够用”：相对深度没有尺度，测不出 metric pos/half，更测不出速度/质量；
- “类别相同 → 给同一个 mass/μ/e 就行”：这正是没有“解决”物理属性的反例（§6）。

---

## 4. 把语义 class 注入 ENTIA：可选方案与代价（本次不改代码）

**现状**：`STATIC_DIM=15` 固定，唯一离散输入是 `type(3)` 与 `shape(4)`；`entity_in` 是
`Linear(36,128)`；`WorldModel.load()` 通过 `entity_in.0.weight` 反推 static_dim。
**没有 class 槽位、没有 class embedding、没有 class 标签。** 以下只是设计选项。

| 方案 | 需要改什么 | 数据 / 训练 | 好处 | 代价 / 风险 |
|---|---|---|---|---|
| **A. 外部 class→物理先验**（推荐先做） | **不改 schema/模型/ckpt**；新增一个映射表/先验模型，把 class→(shape, size, mass, μ, e 分布) 再写进现有 static 15 维 | 需标定表（ABO/材质/工程表/实测），无需重训 ENTIA | 最快、可回退、可逐项消融；接口零变化 | 只是先验，非逐实例；偏差直接进 static；模型无不确定度通道；同类别差异无法解决 |
| **B. 扩展 static：class one-hot / class embedding** | `STATIC_DIM` 15→15+C（或 +d）；`entity_in` 36→36+C；schema 1.1→1.2；索引/断言/文档/加载兼容 | 需 class 标签（94k 集现在没有）；一般从头重训或扩宽首层+微调 S1/S2/S3 | 模型可端到端学“已知类”的物理统计；class 直接进网络 | 数据+重训成本最大；未见类无 embedding；容易把 class 当 shortcut（同形同类过拟合）；不是逐实例测量 |
| **C. 独立 class embedding → concat 进 entity token** | `nn.Embedding(C+1, d_c)`；`entity_in` 36+d_c；处理 UNK token/class dropout | 同 B，另需类标签与类别划分 | 可共享跨类相似度；类 dropout 可让模型在无类时退化到几何 | 同 B；多一个 UNK token；必须做 leave-one-class-out 才能宣称泛化 |
| **D. class-conditioned prior head（辅助网络）** | 新 head/辅助损失：由 class embedding 预测 static 的均值/方差（或分位数）；ENTIA 可继续只吃数值 | 同 B；还可加交互后验 | 有不确定度、可只做正则；与 A 兼容 | 组件更多；需要标定；若 class→physical 无信号（当前数据）会学成噪声 |
| **E. 开放词汇文本 embedding（研究向）** | text encoder（如 CLIP 类）→ class 向量 → 条件 prior | 新数据/对齐 | 可扩展类名 | 未标定、成本高，不建议现在做 |

**关键事实**：在**当前语料**里 `mass/friction/restitution` 与 `shape` 独立采样
（`scenes.py:44-69`；且没有 class），所以方案 B/C/D 若只是给现有数据贴 class 标签，
学到的只会是噪声/记忆；必须先有 **class-conditioned 的生成分布或真实标注**，
才谈得上“class 给物理先验”。否则**A 就够了**——甚至不用叫它学习。

**若将来做 B/C，`STATIC_DIM` 改变会波及**：`schema.activate` 的 1.1 分支、S_SHAPE 索引、
`build_static`、`dataset`、`world_model` in_dim、ckpt 加载的 static_dim 反推、benchmark
兼容性，以及所有依赖“15 维 static”的统计与测试；旧 checkpoint 不能直接加载。
**建议顺序**：先用 A + §5 实验回答“class 先验是否真的改善 h60 / 是否真能辨识参数”；
若没有显著收益，不要为 class 承担改 schema + 重训的成本。

---

## 5. 最小验证实验与 Go / No-go 判据

### 5.1 先分清两个假设（不要合在一起测）

- **H1（状态前端）**：只要 3D 状态估计误差在预算内，YOLO+几何前端就能把 ENTIA 的
  h60 维持在 GT 基线附近。**这条不依赖 class，也不依赖物理属性辨识。**
- **H2（物理属性）**：class 先验（±交互辨识）能给出**逐实例**可用的
  mass/friction/restitution 后验，并改善 rollout。**这条必须单独测；只有 H1 通过不能
  说 H2 通过。**

### 5.2 数据与场景（建议）

1. **复用 MuJoCo 场景与真值**：17 族、4 形状、现有 seed。渲染多视角 RGB + depth + mask
   （≥2 个标定视角；可加 1 个 RGB-D 单视角对照）。**当前仓库没有相机/图像训练管线**
   （manifest 无 camera；只有 Blender 演示回放；pyproject 无 YOLO/cv2 依赖），需要新建
   独立渲染模块；不要改 `vwmodel/` 生产代码，先放 `_scratch/` 或新分支。
2. **划分**：按 episode seed/场景 划分 train/test；test 用未见 seed；可加 leave-one-class-out。
3. **class 定义（H2 才需要）**：
   - 现有 `_body()` 的物理参数与 shape 独立，class 不会有信号。需要先定义 K 个语义类
     及其 `(shape, half, mass, μ, e)` 分布（可用 ABO 的 type/dimensions/weight 做初值 [R9]，
     再配工程摩擦/恢复系数范围）。**这是一份“合成 class prior”，不是现实世界验证**；
   - 最好同时造两份数据：`class-conditioned`（类间参数有差异）和 `class-independent`
     （同类内参数差异也大）。用后者检验“class 先验是否被过度信任”；
   - 真实语义类别数据（例如带材质的物体）当然更好；但需要标注/资产，超出本次范围。
4. **渲染/外观**：给不同 class 不同纹理/颜色；同 class 不同实例要有重量/摩擦变化；
   加随机光照/相机位姿/遮挡。不要只测干净同分布。

### 5.3 实验矩阵（从便宜到贵）

| 编号 | 输入给 ENTIA 的内容 | 回答的问题 |
|---|---|---|
| E0 | GT 状态 + GT static（frozen / audit 原协议） | 复现 `10.636 / 13.453` 的基线 |
| E1 | **只有 class + 2D bbox** | 不能组装 batch → **契约上 No-go**；只作为“信息缺口”的对照 |
| E2 | 单目 RGB(+相对 depth) → 3D 位姿/尺寸 → 估计状态 | 只单目够不够？（预期不够） |
| E3 | RGB-D 单视角 → 估计状态 | 深度+mask 能到多少误差？ |
| E4 | 多视角 → 估计状态 | 误差预算能否达标？ |
| E5 | E4 的估计状态 + **GT** static | 把“状态误差”单独隔离 |
| E6 | **GT** 状态 + class 先验 static | 把“先验参数误差”单独隔离 |
| E7 | E4 的估计状态 + class 先验 static | 端到端 YOLO→ENTIA 现实成绩 |
| E8 | E4 的估计状态 + 交互辨识 static（有已知推/落/滑） | 交互辨识是否救得回物理参数？ |
| E9 | E4 + 逐帧重估噪声 / 换相机/光照/留一类 | 稳健性/OOD；别只看 E7 的漂亮均值 |

**必须同时做的消融**：只估计 pos；+quat；+vel；+half/shape；+params；+contact 评估。
**必须测的族**：不能只报 frozen 6 族——要报 17 族审计；尤其 scatter/stack/collision
这类有 action 的族（mass 先验错更敏感，见 §3.3）。

### 5.4 指标

- 检测：class top-1（held-out 视角/光照）、mAP50-95、置信度校准；漏检/误检/遮挡子集。
- 几何：3D pos 误差中位/RMS/p95；quat 误差（**排除对称轴**）；half 相对误差；
  shape 分类；轨迹 ID switch 率。
- 动力学：`linvel` RMS、`angvel` RMS；估计轨迹的时序抖动。
- 物理：mass 相对误差、μ/e 绝对误差（逐实例）；same-class-different-physics 的可分性；
  class prior 与交互辨识后验的对比（NLL/区间覆盖）。
- 端到端：ENTIA `h6 / h24 / h60 / h120` MPJPE；按族；**contact F1**（用 GT 标签）；
  是否出现穿地/爆炸；是否用到了任何 GT 状态（泄漏检查）。
- 协议：frozen 72 × 3 窗口（6 族）+ 独立审计 102 集（17 族）；同偶数帧网格；
  `model_stride=2, metric_stride=2`（及如用 stride=1 的基线，分开报）。

### 5.5 建议 Go / No-go 判据（待任务方确认）

> 这些是建议阈值，不是实测结论；核心原则是“以 GT 基线的 h60 为锚，以消融隔离
> 状态误差 vs 参数误差”。数值可随部署容差调整。

| Gate | 指标 | GO | NO-GO / 停 |
|---|---|---|---|
| **G0 契约** | 不借 GT 状态/参数/接触，能从图像+日志组装 batch | 全部字段可由估计值+先验填满，shape/维数/mask 正确 | 仍要 GT 才能跑 → 不是前端方案 |
| **G1 检测** | 留出视角 class top-1；mAP50 | ≥95%；mAP50 ≥0.90 | <90%；类别错误直接传进 static |
| **G2 3D 状态**（E4/E5） | pos RMS / p95；quat；half；linvel；angvel | pos **每轴** RMS ≤1 cm（3D RMS≈1.7 cm）且 3D p95 ≤3 cm；非对称 quat ≤5°；half ≤5%；linvel RMS ≤0.05 m/s；angvel ≤0.2 rad/s | 每轴 RMS >2 cm 或 linvel >0.1 m/s；先修前端（深度/多视角/平滑）再谈参数 |
| **G3 端到端**（E7） | 相对 GT 的 Δh60（frozen 与 audit 分别）；按族；contact F1 | Δh60 ≤ +1.0 cm 且 ≤ +10%；无单族 > +20%/ +2 cm；contact F1 下降 ≤0.03；h6 如实报告 | Δh60 > +1.5 cm 或 >15%（任一口径）→ 前端不达标；不要拿均值掩盖族失败 |
| **G4 物理属性**（E8） | 留出实例的 mass/μ/e 误差；同 class 不同实例可分性 | mass 相对误差 ≤25%；μ 误差 ≤0.1；e 误差 ≤0.1；显著优于 class-only 先验 | 仍与 class prior 无差别/不可分 → **“YOLO 解决物理属性”不成立**（只能说给先验） |
| **G5 OOD/稳健** | 未见类、遮挡、距相机变化、光照 | 报失败率；不通过时缩范围 | 一换分布就崩 → 只能声称在训练分布内 |

**解释规则**：

- **仅 E1（class+2D bbox）**：在 G0 就失败，不需进 G2/G3——信息不足，不是调参问题。
- **G1+G2 过、G3 不过**：类别识别不是瓶颈，问题在状态估计/平滑/接触标签/动作对齐。
- **G3 过、G4 不过**：YOLO 前端让 ENTIA 能用（H1 成立），但**物理属性问题没有被解决**；
  只能说“类别+几何给了可用先验”。
- **只有 G4 也过**（有交互数据、逐实例误差达标、优于 prior）：才可称“部分解决实例级
  物理属性辨识”，且必须说明协议/场景分布。

### 5.6 为什么“仅类别+bbox 不能直接喂 ENTIA”

1. **维度/契约**：ENTIA 每实体每步要 36 个数值（含 type/shape 两组 one-hot）+ glob/mask；`class` 是离散字符串，
   当前 `schema.py` 没有它的位置；`bbox` 是 4 个像素坐标。二者无法张成 3D 状态。
2. **信息**：单目 2D bbox 只给一个视锥（ray/frustum），沿射线的深度未知 ⇒ metric `pos`
   不确定；**单视角里朝向完全不可见**；单帧没有速度；半尺寸即使有类别先验也要靠深度/
   多视图/拟合；质量/摩擦/恢复/阻尼是隐藏在动力学里的；action 是视频外的信息。
3. **接触/标签**：contact 是 3D 几何算出来的监督/输出，不是 bbox 重叠。
4. **训练分布**：当前模型从未见过 class/图像特征；没有 class 标签；现有物理参数与
   class 独立采样。把 class 硬编码成某个维，模型只能把它当噪声/过拟合对象。
5. **定义**：若你写一个 `class+bbox → 36维` 的网络，那是**一个新的状态估计器**，需要
   新的监督数据；这已经不是“把 YOLO 输出直接喂给 ENTIA”，而是从零训练的桥接模块。

---

## 6. 回答用户原问题：YOLO 是否解决了物理属性问题？

**没有。**

**YOLO 解决的是**：“画面里有哪些类别、它们各自的 2D 框在哪、置信度多少”。它给
ENTIA 提供的是**感知入口**：知道有哪些物体、可以据此选 class 先验、做实例分割与跟踪的
起点。

**物理属性问题**（ENTIA 的 `mass / friction / restitution / damping` 以及 `contact`、
`action` 等）是**反问题**：

- **类别先验只能给“典型范围”**：shape/type/尺寸/质量区间/材料摩擦区间。它是有用的
  **初始化/正则**；但同类别实例差异、表面状态、充装量、温度/湿度、地面材质都能让真实
  参数偏离，它不提供逐实例的测量；
- **质量**：无外力时 `F=ma` 的 `F` 与 `m` 只以比值出现；有已知力/加速度或交互实验
  才可辨识。类别给的是先验，不是值；
- **摩擦/恢复系数**：要有滑动/碰撞等交互才可辨识；且它们是**接触对/速度/引擎**相关的
  参数（本项目 μ 用 `max(f1,f2)`，e 用显式法向冲量），不是物体贴一个标签就完事；
- **阻尼**：当前语料全 0，类别先验无信息；只能靠衰减/辨识或默认值；
- **contact / action**：来自 3D 几何与执行器日志/传感器，YOLO 一无所知。

**如果“解决”指“YOLO 识别物体后，ENTIA 就能准确预测”：** 当前也做不到，因为：
（i）没有 class 输入通道、没有图像训练；（ii）只给 class+2D bbox 无法拼出 3D 状态；
（iii）即便补齐 3D 状态（深度/多视角/跟踪/拟合），我们也要验证误差是否在 h60 预算内
（本报告探针给出 1 cm / 0.05–0.1 m/s 级的紧张预算）；（iv）即便状态准确，class 先验也
不是实例物理参数。**正确落地是拆成两件事：YOLO/几何做前端（可做，但需做实验），
物理参数做交互辨识/标定（不能省）。**

**什么才算“解决了”？** 至少同时满足：

1. 3D 位姿/速度估计在留出集达到预算（例如 §5.5 G2）；
2. 逐实例物理参数（mass/μ/e，必要时 damping）相对 class prior **显著改善**，且能区分
   同类别不同物理的实例（G4）；
3. 端到端 h60 在 frozen 与 17 族审计上保持在 GT 基线 +1 cm 内（G3），并报告失败边界；
4. 上面结果不依赖 GT 状态/参数/接触，不是只在一个类/一个视角/一个干净场景上成立。

**现在就能做的下一步**：用 §5 的 E0/E4/E5/E7 跑一遍“状态估计→ENTIA”的闭环，先回答
H1；不要先花大代价改 schema 加 class，直到有 class-conditioned 数据并验证 H2。

---

## 7. 附录：证据、复现与引用

### 7.1 本报告实测证据（全部 `_scratch/`，只读调用生产代码）

| 脚本 / 产物 | 用途 | 关键结果 |
|---|---|---|
| `_scratch/inspect_yolo_inputs.py` | manifest 审计 | 94,534 集、185 shard、17 族；keys 无 class/camera/image/depth；`n_ent` 3–29 |
| `_scratch/inspect_static_stats_all.py` | 12 shard static 分布 | dynamic 42,585 / static 10,892 / kinematic 0；mass、friction、rest 范围；damping 全 0 |
| `_scratch/check_vel_frames.py` | 速度坐标系实测 | linvel≈世界系 FD；angvel≈体坐标 `Rᵀω_world` |
| `_scratch/inspect_frozen_composition.py` | frozen 72 构成 | 693 实体；动态 box 398、sphere 85、cylinder 64、capsule 62 |
| `_scratch/yolo_sensitivity_probe.py` → `.json` | 初始帧/static 扰动 → h6/h24/h60/h120 | 基线精确 0.345/2.481/10.636/22.968；全量 28 条件在 JSON，§3.3 摘录主要条件 |
| `_scratch/yolo_sensitivity_byfam.py` → `.json` | 按族 h24/h60 | mass×2: scatter 11.38→13.68、stack 3.24→4.15 |
| `_scratch/bench_check.json` | 官方 `tools/bench_fast.py` 重跑 | 与 §1.3 数字一致 |
| `_scratch/debug_quat_perturb.py` | 验证 quat 扰动真进了模型 | 45° 规格 → 动态体平均 geodesic 40.9°；非动态差为 0；首步 dv 有变化 |

复现：

```powershell
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe _scratch\inspect_yolo_inputs.py
.\.venv\Scripts\python.exe _scratch\yolo_sensitivity_probe.py
.\.venv\Scripts\python.exe _scratch\yolo_sensitivity_byfam.py
.\.venv\Scripts\python.exe tools\bench_fast.py runs\loop\best_v12\ckpt_final.pt `
    --model-stride 2 --metric-stride 2 --horizon 120 --windows 3 `
    --out _scratch\bench_check.json
```

### 7.2 关键源码位置

- `vwmodel/schema.py:28-47`（维度/形状/type）、`:82-93`（采样域）、`:100-121`（`build_static`）、`:136-143`（`build_glob`）。
- `vwmodel/models/world_model.py:59-86`（36 维 input 拼接）、`:102-106`（contact head）、`:144-155`（积分与 static 锁定）。
- `vwmodel/data/dataset.py:154-164`（batch 返回的 key；无 class/contact）。
- `vwmodel/data/shards.py:12-18`（打包数组）、`:92-110`（manifest；`backend: blender` 是旧字段，episode 里是 mujoco）。
- `vwmodel/factory/contact_label.py:14`（tol=0.02）、`:86-95`、`:155-229`（shape-aware 接触）。
- `vwmodel/train/engine.py:25-44`（contact 目标在训练时由几何现算）。
- `vwmodel/factory/backends/mujoco_backend.py:198-216`（速度/接触采集）、`:218-244`（static/glob/meta）。
- `vwmodel/factory/scenes.py:44-69`（mass/μ/e 与 shape 独立采样）、`:18-20`（ground 设置）。
- `vwmodel/api.py:51-98`（`new_scene` 组装）、`:100-122`（`rollout`）。
- `runs/loop/best_v12/score.json`、`runs/VERIFICATION_STRIDE2.md`（h6/h24/h60/h120 与协议）。
- `tools/bench_fast.py:84-89, 92-118, 120-184`（窗口、步长、指标定义）。

### 7.3 公开资料与许可（用于工具选型，不表示本项目已使用）

| 来源 | 用途 | 许可 / 备注 |
|---|---|---|
| [Ultralytics YOLO docs — Tasks](https://docs.ultralytics.com/tasks/)；[repo](https://github.com/ultralytics/ultralytics) | YOLO 任务/输出：detect 的 boxes，segment 的 masks，pose 的 keypoints，OBB 等 | 代码 **AGPL-3.0**（[LICENSE](https://github.com/ultralytics/ultralytics/blob/main/LICENSE)），另有 Ultralytics Enterprise 商业许可；AGPL 的网络服务/分发需评估合规 |
| [COCO dataset](https://cocodataset.org/)；[COCO terms](https://cocodataset.org/#termsofuse)；[Ultralytics COCO docs](https://docs.ultralytics.com/datasets/detect/coco/) | 80 检测类；只有 2D 标注 | 标注 **CC BY 4.0**；图片来自 Flickr、受各自版权条款约束；**无 mass/friction/restitution** |
| [YOLO-World](https://github.com/AILab-CVC/YOLO-World) · [arXiv:2401.17270](https://arxiv.org/abs/2401.17270) | 开放词汇 2D 检测 | 仓库 README 标注 **GPL-3.0**；仍是 2D box，无 3D/物理 |
| [SAM 2](https://github.com/facebookresearch/sam2) · [arXiv:2408.00714](https://arxiv.org/abs/2408.00714) | 图像/视频实例 mask；类别无关 | **Apache-2.0**（模型/代码） |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) · [arXiv:2406.09414](https://arxiv.org/abs/2406.09414) | 单目相对深度 | Small **Apache-2.0**；Base/Large/Giant **CC-BY-NC-4.0**（README）；需尺度锚点才能 metric |
| [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) · [arXiv:2308.04079](https://arxiv.org/abs/2308.04079) | 多视角场景的重建/新视角渲染 | **Inria/MPII 非商业研究许可**（见 LICENSE.md）；需相机位姿；不是状态估计器 |
| [FoundationPose](https://github.com/NVlabs/FoundationPose) · [arXiv:2312.08344](https://arxiv.org/abs/2312.08344) | RGB-D 6-DoF 物体位姿/跟踪；需物体 CAD | **NVIDIA 非商业许可**（LICENSE）；test-time novel object 需 CAD |
| [GradSim](https://gradsim.github.io) · [arXiv:2104.02646](https://arxiv.org/abs/2104.02646) | 可微仿真→从视频做 mass/friction/elasticity 系统辨识 | 论文/项目页；研究路线，非现成通用器件 |
| [ABO](https://amazon-berkeley-objects.s3.amazonaws.com/index.html) · [arXiv:2110.06199](https://arxiv.org/abs/2110.06199) | 类目元数据：`item_weight`、`item_dimensions`、`material`、`product_type` | **CC BY 4.0**；`item_weight` 是目录/运输重量，非惯性质量；无摩擦/恢复系数 |
| [MuJoCo](https://github.com/google-deepmind/mujoco) · [free joint docs](https://mujoco.readthedocs.io/en/stable/overview.html#floating-objects) | 训练数据生成/仿真 | **Apache-2.0**；free joint：线速度世界系、角速度体坐标 |
| [ObjectFolder](https://github.com/rhgao/ObjectFolder) | 多感官物体资产（可作外观/材质来源的候选） | **CC BY 4.0**；非物理参数真值表（若要使用请先读其数据说明） |

正文中使用的编号链接：

[R1]: https://docs.ultralytics.com/tasks/
[R2]: https://cocodataset.org/
[R3]: https://github.com/AILab-CVC/YOLO-World
[R4]: https://github.com/facebookresearch/sam2
[R5]: https://github.com/DepthAnything/Depth-Anything-V2
[R6]: https://github.com/graphdeco-inria/gaussian-splatting
[R7]: https://github.com/NVlabs/FoundationPose
[R8]: https://gradsim.github.io
[R9]: https://amazon-berkeley-objects.s3.amazonaws.com/index.html

### 7.4 本报告的局限

- 没有做 §5 的渲染/YOLO 训练实验（本次限制是只读分析，不训练大模型、不下载大文件）；
  所以**没有**“YOLO 实际 class 准确率/3D 误差”的实测数字。§3.3 是初始帧扰动探针。
- 探针只覆盖 frozen 72（6 族）与当前最佳 checkpoint；未测 h60 以外指标/contact F1；
  只做一次初始扰动，非逐帧重估；按族表只对 7 个条件跑了（§3.3）。
- 本报告把 `mass/friction/restitution` 看作“物理属性”；`shape/half/type` 更偏几何/角色，
  但仍列出因为它们同样是 ENTIA 的 static 输入、也常被“class 先验”混淆。
- 现实世界的类目/材料先验需要你方数据来标定；本报告不提供可外推的“典型质量/摩擦表”。
- 文中所有“GO 阈值”是建议，不是已验证结论；最终应由任务方按部署容差确认。
