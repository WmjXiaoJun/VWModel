# 物理参数先验：class → MuJoCo → ENTIA

> task-5 · 2026-12-20 · 只读调研（未改 `vwmodel/`、未训练模型）
>
> 交付：本报告、`configs/physics_priors.json`（draft）、`_scratch/physics_priors_pilot.py`、
> `_scratch/physics_priors_pilot_results.json`、`_scratch/build_physics_priors_config.py`。
> 只写 `runs/`、`configs/`、`_scratch/`；外部来源与本地只读证据分别列在 §7。

## 0. 结论摘要（先看这里）

1. **可以做的是“带不确定度的 class 先验模板”，不是“一个类一个真值表”。**
   每个模板给出 `(shape, half, mass, friction, restitution, damping)` 的**范围**、工况和来源；
   生成 MuJoCo 场景时从范围里采样。篮球/足球的**质量、周长、官方回弹测试**来源强；
   玻璃杯容量/空重/尺寸有零售产品实测；桌面和地板的摩擦、恢复系数大多只能给**粗先验**，
   且必须是 object–surface 的 **pair** 属性。
2. **建议模板数：核心 14 个模板 = 5 个动态物体类**（`basketball`, `soccer_ball`,
   `glass_cup_small`, `glass_cup_medium`, `glass_cup_large`）+ **4 个桌面材质** +
   **5 个地面材质**；再加 3 个低置信扩展（`book`, `brick`, `plastic_cup`）→ **17 个**。
   本轮最小 pilot 用了 **8 个 object class template**（5 核心 + 3 扩展）× 5 地面 + 4 桌面 × 2
   物体的 **48 集** MuJoCo（`vwmodel.factory` 真后端）；用现有 `qa.check` **48/48 通过**，
   但它只说明“生成不炸”，**不说明先验正确**（§5）。
3. **ENTIA 当前没有 class 槽**。第一版请不要改 schema：class 只作为采样键；若需要留痕，
   在 sidecar/逐 entity 元数据里存 template id。真要把 class 作为输入，需要
   `STATIC_DIM=15→15+C`、`entity_in` 改宽、重新生成带 class 的数据、重训、leave-one-class-out
   验证；当前 94,534 集语料无 class 且物理参数与 shape 独立采样，给旧数据贴 class 没有信号。
4. **摩擦是 pair 属性，且现有引擎把它折叠成一个标量。** `scenes.GROUND_FRICTION=0.0`，
   MuJoCo 对同优先级 geom 默认逐元素取 **max**，所以现状是
   `effective μ = max(0, f_body) = f_body`。要表达某 class×某地面的 pair μ，就把该 pair 值写进
   动态物体的 `friction`（本 config 的采样法）；不要把物体 μ 和地面 μ 分别采样再平均。
   若想让“地面材质”本身出现在 static 里，需要把地面 `friction` 也设为该 μ 并重训/重测。
5. **restition 与 damping 不能想当然：**
   - 后端不是用 MuJoCo `solref` 做反弹，而是在每个 substep 后**显式加法向速度冲量**
     （`_restitution_pass`，`vn_in≥0.2 m/s` 才生效）；e 是“可调的 knob”，不是直接物理测量。
   - **v1.1 全量数据 damping 全 0，且 `build_xml` 根本没有写 damping**。这一维目前是死通道；
     不要在 class 先验里填“阻尼”，一律 0；要支持阻尼必须先改 backend 并重生成数据。
   - 官方球类的 e 是从**特定跌落高度**（篮球 1.8 m、足球 2.0 m）的回弹规范反推，且测量基准
     （底 vs 顶）不同；它只在该速度/地面/温度附近是合理先验。不能当全速度真值。
6. **玻璃杯破裂不在当前能力内。** MuJoCo/ENTIA 无断裂、碎片、损伤状态。建议：
   **（a）首版作为“不可破碎的刚性近似”只用低能量、无破裂工况，或（b）直接从训练里跳过，
   只作 OOD demo。** 两种都必须明写“玻璃杯不是真的这么弹/摔不碎”。玻璃杯还是**空心壳体**，
   用同质量实心圆柱会有约 2×（对称轴）/3.5×（横轴）的转动惯量偏差；schema 无惯量字段，
   无法修正（§3.3、§4）。
7. **“class 先验 vs 真值 static”的 ENTIA 灵敏度（引用已有 `YOLO_TO_ENTIA.md` 探针，不重跑）：**
   基线 frozen h60 = 10.636 cm；`mass×2` = +0.57 cm（scatter +2.30、stack +0.91）；
   `friction +0.3` = +0.47 cm（scatter +1.11）；`restitution×2` = +0.04 cm；
   组合“现实” = +0.91 cm（+8.6%）、组合“悲观” = +2.70 cm。篮球/足球的 mass 先验宽度（±5–7%）
   远小于这些扰动；**玻璃杯若合并全部容量、或空/满不分，质量范围可达 ×2–4，属 mass×2 级别**；
   **地面材质弄错造成的 μ 差 0.2–0.4，落在 friction +0.2/+0.3 档**。详见 §5.2。
8. **数据质量判断：够写 draft config（已写），但不足以当“真实物理参数表”。**
   官方球类与尺寸/密度/空重可作高/中置信先验；玻璃–木/玻璃/金属/塑料的 μ 有论文学斜坡实测；
   tile/concrete/carpet/grass 的 object–floor μ、玻璃/砖的 e、大多数 table 材料 e 都是
   **低置信/占位**，必须在报告和 config 里显式标出、并用交互实验校准。

---

## 1. 当前 ENTIA 契约：先验必须适配什么

依据 `vwmodel/schema.py`（唯一真源）、`vwmodel/factory/scenes.py`、
`vwmodel/factory/backends/mujoco_backend.py`、`runs/DATA_SOURCES_2026-12-20.md`、
`YOLO_TO_ENTIA.md`。

### 1.1 static 15 维（schema 1.1，当前数据与 checkpoint）

| idx | 字段 | 编码 | 范围/备注 |
|---:|---|---|---|
| 0 | log mass | `log1p(mass)/log1p(20)` | 采样域 0.1–20 kg；**只有 log1p，没 clip** |
| 1 | friction | `clip(f,0,1)` | 单一标量；**不是 μs/μk 两个** |
| 2 | restitution | `clip(e,0,0.95)/0.95` | 高于 0.95 被截断 |
| 3 | lin_damp | `lin_damp/0.5` | 仅记录，当前 MuJoCo **未应用** |
| 4 | ang_damp | `ang_damp/0.5` | 同上 |
| 5:8 | type one-hot | dynamic / static / kinematic | 语料 kinematic=0 |
| 8:11 | half extents | `half / 16` | 名义采样域 0.05–0.6 m；`build_static` **不 clip**；现有数据有 half≈0.035（domino） |
| 11:15 | shape one-hot | box / sphere / cylinder / capsule | **几何基元**，不是语义 class |

> 注意：`schema.py` 在未设 `VWMODEL_SCHEMA` 时默认 1.0 → `STATIC_DIM=14`；当前数据/最佳 ckpt
> 是 1.1（15 维，含 capsule）。本报告、config 均按 **1.1 / 15 维**。使用前
> `schema.activate("1.1")` 或设 `$env:VWMODEL_SCHEMA="1.1"`。
>
> 另有 7 维 glob、13 维动态量（pos/quat/linvel/angvel）、6 维 action；实体上限 32。

**没有的字段：** class / material / instance id、转动惯量/惯量张量、质心偏移、球压、
滚动阻力、断裂/损伤、湿滑度、温度。它们只能作为**采样先验/上下文**，不能塞进静态向量就假装网络能看见。

### 1.2 摩擦：单标量 + max 合成 + 地面恒 0

- `scenes.py:19` `GROUND_FRICTION = 0.0`；ground/table/wall/ramp/step 等 static 支撑的 friction
  基本都是 0。
- `mujoco_backend.build_xml` 给每个 geom 写 `friction="{e.friction} 0.005 0.0001"`，
  `condim=3`（`mujoco_backend.py:63-66,84-91`）。MuJoCo 对等优先级 geom 的 3 个摩擦系数**逐项取
  max**，可用 `option/fricmix` 改为 geometric/min；见
  [MuJoCo Modeling — Contact parameters](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters)。
- 因此当前有效滑动 μ = `max(f_body, f_ground)` = `max(f_body, 0)` = **f_body**。
  - **pilot 采样法（不改 schema）**：从 `(object_material, surface_material)` pair 表采一个 μ，
    写进动态物体的 `friction`；地面/桌面 friction 仍 0。这样 `effective μ` 就是 pair 值。
  - 若想让地面材质作为 static 特征可见：把 ground 的 friction 也设成该 μ（`max(μ,μ)=μ`）。
    但现有语料 static friction 几乎恒 0，这是分布改变 → **须重新生成、重训、OOD 检查**。
  - **不行**：把物体 μ、地板 μ 各自独立采样再取平均 —— 引擎不是这个合成律。
  - 多物体互撞时，两个动态物体接触的 μ 是 `max(μ_i, μ_j)`；每物体只有一个槽，不能同时精确表示
    “玻璃杯–木地板”和“玻璃杯–铝桌腿”两个不同 pair。pair 先验被折叠进 per-object 标量，
    这是当前 schema 的结构性近似。
- `friction` 只有一个滑动系数；论文里 μs > μk、速度依赖、静摩擦 stick 阈值都不表达。
  config 的 range 跨 μk–μs（偏大），是**保守的不确定度**，不是标定过的置信区间。
- 只有滑动摩擦（condim=3）：`friction` 的 torsional=0.005、rolling=0.0001 是固定死值，
  没有按 class/地面调过。**滚动阻力**（足球–草坪尤其重要）没有建模，不要用“μ”代替。

### 1.3 恢复系数：显式冲量，不是 MuJoCo 软接触反弹

`mujoco_backend._restitution_pass`（`mujoco_backend.py:100-136`）：每个 substep 保存碰前速度，
mj_step 后若接触且 `e≥0.02`、`vn_in≥0.2`、物体尚未分离，就把该动态体的法向速度改成
`v_n' = v_n - vn_now*n + e*vn_in*n`。所以：

- `e` 是后端显式注入的“出/入法向速度比”，不是 MuJoCo `solref` 的自然回弹；
- 由于每 substep 可能多次接触、与其它接触/约束耦合，实际轨迹的等效 e 不一定等于输入 e；
- MuJoCo 端 `rest` 只在受碰的**动态体**上读；static 的 `restitution` 不参与回弹（但会进 static 向量）。
- 物理上 e 取决于速度、表面、温度、球压、磨损、多次碰撞；官方规范只给了一个跌落高度（速度）下的
  bounce 标准。**把 e 当 class 常量是简化**；本 config 仅在“官方测试速度附近 + 对应地面”有较高置信。

### 1.4 damping 是死通道

- 全量 v1.1 的 `static[:, :, 3:5]` 都是 0；`_body(damp=...)` 默认 0；
  `mujoco_backend.build_xml` 从头到尾**没有写 XML damping 或 `dof_damping`**。
- 所以：**当前不要生成非零 damping**；`config` 中全部 `0`。将来要加，需要 backend 给自由关节
  写 `damping`（先 200 集 A/B 验证生效）、重生成数据、重训；`DAMPING_VALUES={0,0.1,0.5}`。

### 1.5 action 的现状决定了“mass 先验”的作用域

- 只有 xyz 外力；`action[...,3:6]` 恒 0；**所有 `_push` 方向都是 `(1,0,0)`**。
  16 shard 抽样中只有约 **0.12%** 的 `(t,n)` 帧 action 非零，且 12/17 族有 action，5 族完全没有。
- 没有 action 的 freefall/ramp/pile 等族里，mass 不影响自由落体运动；mass 先验影响主要出现在
  collision/stack/scatter/table 等有外力的族（探针里 scatter mass×2 的 +2.30 cm 是最大之一）。
- 若要让 class 先验真正“被用上”并有信息量，需考虑增加 3D 方向、多体、变幅值的 action——
  但这超出本次 class 先验任务，且会改变数据分布，应单独做对照。

### 1.6 compound / contact / class 的边界

- `parts`（如 furniture 桌腿）只进 MuJoCo XML；**ENTIA 的 static 与几何 contact label 只看主 primitive**
  （`contact_label` 用 shape/half）。所以桌子模板用“箱形桌板”最干净；若加桌腿，不要声称
  ENTIA 看到了桌腿或接触标签包含桌腿。
- 当前数据生成 `scenes._body` 的 mass/friction/restitution 与 shape **独立随机采样**，
  且没有 class。因此现有 94,534 集不能用来训练“class→物理”的条件先验；要验证必须新生成
  class-conditioned 数据。
- `action` 是 sparse 的、全 +x；本 pilot 也没加 action，只验证生成 QA。若要检验 class 先验对
  ENTIA 的影响，应走 §5 的 E6 或新数据对照。

---

## 2. 证据等级、单位与使用规则

| 标记 | 含义 |
|---|---|
| **A** | 官方法规/测试标准（FIBA、IFAB、FIFA、ISO、GB/T、ASTM/ANSI） |
| **B** | 同行评议测量/学位论文（有实验条件） |
| **C** | 厂家数据表 / 零售产品尺寸与重量（产品级实测，不等于物理实验） |
| **D** | 工程手册/汇总表（二手汇编，可作量级锚；不应当“第一手”） |
| **E** | 由 A/B/C 推导或工程判断（必须写明推导，属“需核实”） |

- **范围不是置信区间。** config 用 uniform range，`confidence` 是证据强度，不是“95% 覆盖”。
  范围有 purposely 的加宽（例如 friction）；使用前应知道这是先验不确定度。
- **物料先验不是实例测量。** 同一类 (class) 内个体会因容量、充装、磨损、湿度、温度、球压、
  制造差异、表面处理而偏移；这类偏移必须靠称重/传感器/交互辨识修正。
- 本 config 所有数字**都能回溯到 JSON 的 `sources`**；`confidence=low` 的格子明确写了
  “placeholder / extrapolated / needs calibration”。
- 单位全部 SI（kg、m、s、N、无量纲 1；压力另标 atm；容量 mL）。
  1 atm = 101 325 Pa；1 bar = 100 000 Pa。

---

## 3. 各类先验与证据

### 3.1 篮球（FIBA size 7）

**官方规则（A）**

- FIBA 2024 Equipment §2.4 / Table 1：size 7 周长 **750–770 mm**、质量 **580–620 g**；
  从约 **1800 mm**（球底测量）自由落到场地 → 回弹 **1035–1085 mm**（球底测量）。
  [FIBA Official Basketball Rules 2024 — Basketball Equipment (PDF)](https://assets.fiba.basketball/image/upload/documents-corporate-fiba-official-rules-2024-official-basketball-rules-and-basketball-equipment.pdf)
- 2024 年西班牙 CSD 的 NIDE 2024（BLC）转写文本给出较宽口径：男赛用球周长 **749–780 mm**、
  质量 **567–650 g**；从 **1.80 m（地面→球底）**落下，回弹 **1.20–1.40 m（地面→球顶）**。
  [CSD NIDE 2024 BLC (PDF)](https://www.csd.gob.es/sites/default/files/media/files/2024-09/BLC_BALONCESTO_2024.PDF)
  - 两套口径不一致（现行 FIBA Equipment 更窄）。**config 用并集作 prior**，标了来源；
    若做“FIBA Level-1 认证器材”口径，请改用 580–620 g / 750–770 mm。

**派生量（E，写明公式）**

- 半径 `r = C/(2π)`：C=749–780 mm → **0.1192–0.1241 m**；
  C=750–770 mm → 0.1194–0.1225 m。
- **e 不能直接用 1.2/1.8 或 1.4/1.8。** FIBA Equipment 底→底：`sqrt(1.035/1.8)=0.758` 到
  `sqrt(1.085/1.8)=0.776`。CSD 文本是“底→顶”：初始球心高 `1.8+r`，回弹球心高 `H_top−r`，
  `e=sqrt((H_top−r)/(1.8+r))`；r=0.1192–0.1241 时 **0.748–0.817**。
  （若错用同参考高度比，会得到 0.816–0.882，偏高。）
- 本 config 的篮球 wood 地面 e = **[0.748, 0.817]**，**高置信**（official test,
  低空 1.8 m 跌落速度≈5.9 m/s、硬木/场地）。其它地面 e 是低置信占位。
- 篮球是充气球壳：薄球壳 `I=(2/3)mr²` vs 同质量实心球 `(2/5)mr²` → **惯性约 ×1.67**。
  MuJoCo 按实心球算；ENTIA 无惯量槽。滚动/旋转动力学会有系统偏差。
- FIBA Equipment 2024 只要求“标出推荐充气压力”，没有给固定压力数值；**不要编一个 psi/bar 先验**。
  官方用 bounce 特性约束充气。

**摩擦（D/E，低置信）**

- 未找到“某具体比赛篮球–某具体木地板”的官方 μ。用工程表作代理：
  leather–wood 0.3–0.4、leather–oak 0.61/0.52、rubber–dry concrete 0.6–0.85、
  rubber–dry asphalt 0.9/0.5–0.8（[Engineering ToolBox](https://www.engineeringtoolbox.com/friction-coefficients-d_778.html)）。
  config 篮球–木地板 μ 取 **[0.45,0.80]**（宽、低置信）；混凝土 [0.55,0.85]；其余为
  [0.45–0.90] 的粗分区。**必须用实测校准**（见 §5.4）。

**质量 range**：0.567–0.650 kg（宽口径）；若只做现行 FIBA Equipment：0.580–0.620 kg。
**形状**：sphere（硬球在 MuJoCo 就是球，不是带瓣纹的网格）。

### 3.2 足球（FIFA size 5）

**官方规则（A）**

- IFAB Laws of the Game 2025/26 Law 2：周长 **68–70 cm**、质量 **410–450 g**（比赛开始时）、
  气压 **0.6–1.1 atm**（600–1100 g/cm²，海平面）。
  [IFAB Law 2](https://theifab.com/laws/latest/the-ball/) ·
  [The FA 官方 PDF 副本](https://www.thefa.com/-/media/files/thefaportal/governance-docs/laws-of-the-game/2025-26/law-2---the-ball.ashx)
- [FIFA Quality Programme for Footballs Testing Manual 2018](https://digitalhub.fifa.com/m/4e93a32cd03542cf/original/testing-manual-fifa-quality-programme-for-footballs-2018.pdf)：
  - §3.3：球从 **2.00±0.01 m（球底）**落到固定金属砧；回弹高度按球底测。
  - §4.1：size 5 室外球 20 °C 回弹 **135–155 cm**（FIFA Quality Pro）/ **125–155 cm**
    （FIFA Quality、Basic）；质量 420–445/410–450 g。
  - 手册还有 5 °C 列（例如 Quality Pro 125–155 cm）；温度会改变 e。
- 派生：`r=C/(2π)`→ **0.1082–0.1114 m**；e_anvil = `sqrt(h/2.00)`：
  - 135–155 cm → 0.821–0.880；125–155 cm → 0.791–0.880。
  - config 用 **[0.79,0.88]** 对 “metal/刚性表面” e；这是一阶低置信（金属砧 ≠ 一般地面）。
- 草：
  - 天然草地：Thomas 2024 论文摘要报告 **COR（出/入速度比）56–76%**（干草：TifTuf 69%、Midnight 56%；
    轻度灌溉：74–76%，一个处理 63%）；**倾斜反弹**，不是垂直；全文 embargo（只读摘要）。
    [TRACE 论文页](https://trace.tennessee.edu/entities/publication/2ae24bec-7464-40d9-ba50-18f611c3b24f)
    → config 的 `floor_grass` 足球 e 用 **[0.56,0.76]**（中等置信，工况受限的 thesis）。
  - 人工草（FIFA 2024）：2.00 m 落球回弹 **0.60–0.85 m**（Quality Pro）/ **0.60–1.00 m**（Quality）
    → e **0.55–0.71**；ball roll 从 1.000 m 高斜坡滚动 **4.0–8.0 m / 4.0–10.0 m**。
    [FIFA Turf Test Methods 2024](https://digitalhub.fifa.com/m/7cfc3106515eb3e2/original/FIFA-Quality-Programme-for-Football-Turf-Test-Manual-I-Test-Methods-April-2024-edition.pdf) ·
    [FIFA Turf Test Requirements 2024](https://digitalhub.fifa.com/m/44e19efa8822f5e/original/FIFA-quality-programme-for-football-turf-Test-Manual-II-Test-requirements-April-2024-edition.pdf)
    - 由 1.000 m 高斜坡 → 滚 4–10 m，等效滚动损失比 `h/L≈0.10–0.25` 量级；这是
      **effective rolling loss**，不是库仑 μ，**当前 MuJoCo 没建滚动阻力**。
  - 人工草没有列入 v1 的独立 surface（v1 `floor_grass` 特指天然草）；可在后续加 `floor_turf`。
- config 足球木头/玻璃/塑料/瓷砖/混凝土 e 均为低置信占位。

**摩擦（D/E，低置信）**：没有找到足球–草/草皮的一手 μ 测量。config 对草地取 [0.40,0.90]，
对其它硬地取 [0.45–0.85]。**这是暴露的占位，必须实测**；不能拿“滚动损失 0.10–0.25”
冒充滑动 μ。

**质量先验宽度**：410–450 g（±4.7%）；相对 ENTIA 的 `mass×2` 扰动是小量（§5.2）。

### 3.3 玻璃杯（不同容量）

玻璃杯是**空心**、锥度/壁厚不一的产品；ENTIA 只有实心 primitive。这里用
**圆柱外包络 `Cylinder(r,r,h/2)`** 作代理，质量取产品空重。容量与质量来自 IKEA 零售页
（每件=多件装净重÷件数；零售重量不是实验室称量，但属产品规格级 C）。

| 模板（空杯） | 容量范围 | 产品例（来源） | 高度 | 直径/半径 | 空重 | 采集 mass range |
|---|---:|---|---:|---|---:|---:|
| `glass_cup_small` | 150–290 mL | IKEA VARDAGEN 20 cl：6 件净 1.02 kg→0.17 kg/件 | 10 cm | —（半径先验 0.030–0.042 m） | 0.17 kg | **0.14–0.25 kg** |
| | | IKEA 365+ 20 cl：高 9 cm；6 件毛 1.15 kg | 9 cm | — | （毛重，不除数） | |
| `glass_cup_medium` | 300–400 mL | IKEA POKAL 35 cl：高 14 cm、直径 9 cm、0.38 kg | 14 cm | r=4.5 cm | 0.38 kg | **0.16–0.42 kg** |
| | | IKEA VARDAGEN 31 cl：高 11 cm、4 件净 1.00 kg→0.25 kg/件 | 11 cm | — | 0.25 kg | |
| | | IKEA PILLERSTARR 30 cl：高 9 cm、4 件净 0.64 kg→0.16 kg/件 | 9 cm | — | 0.16 kg | |
| `glass_cup_large` | 450–600 mL | IKEA LODRÄT 50 cl：高 16 cm、直径 8 cm、0.39 kg | 16 cm | r=4.0 cm | 0.39 kg | **0.32–0.50 kg** |

来源（逐一核实，C 级）：
[POKAL 35cl](https://www.ikea.com/ca/en/p/pokal-glass-clear-glass-10270478/) ·
[LODRÄT 50cl](https://www.ikea.com/es/gl/p/lodrat-vaso-de-cervexa-vidro-incoloro-50209337/) ·
[VARDAGEN 20cl](https://www.ikea.com/tw/en/products/glassware/drinking-glasses/vardagen-art-40286915) ·
[IKEA 365+ 20cl](https://www.ikea.com/es/ca/p/ikea-365-got-vidre-incolor-50278359/) ·
[VARDAGEN 31cl](https://www.ikea.co.id/en/products/glassware/drinking-glasses/vardagen-art-70567594) ·
[PILLERSTARR 30cl](https://www.ikea.cn/cn/zh/p/pillerstarr-pi-le-si-ta-bei-zi-30597343/)

- **空 vs 满**：水密度约 0.997 kg/L（[USGS](https://www.usgs.gov/special-topics/water-science-school/science/water-density)）。
  20/35/50 cl 全满分别加 **0.20/0.35/0.50 kg**，约为空杯质量的 1.2–3 倍，还会抬高整体质心。
  config 给 `fill_state` 公式但**默认空杯**；若 class 里分不清空/满，**不要用一个质量先验**。
  液体晃动不在模型里——若要做“装水杯”，只能把水当刚体附加质量，不能声称模拟了晃荡。
- **惯性偏差**：同质量实心圆柱 `I_z=0.5mr²`，薄壁开口圆筒 `I_z≈mr²`（约 2×）；横向
  r=0.04、h=0.14 时约 3.5×。MuJoCo density=mass/volume 只能保总质量，**转动惯量偏小**。
  真实杯有厚底，偏差没到 2× 那么夸张，但方向明确。ENTIA 的 shape=cylinder 无法携带该差异。
- **摩擦**（注意 IOP 表格是“行=plane surface，列=load base”；以下均为**玻璃块在对应平面上**）：
  IOP 2021 干、清洁小块斜面实测 **玻璃–木：动 0.254±0.002 / 静 0.518±0.005**；
  玻璃–玻璃 0.195/0.301；玻璃–铝 0.204/0.342；玻璃–亚克力 0.215/0.358（Table 3/5）。
  → config `glass` 对 wood/glass/metal/plastic 的 range 分别约 [0.20–0.55]/[0.15–0.40]/
  [0.15–0.40]/[0.15–0.40]（中置信，实际杯体/地面不同仍要重测）。
  对 tile/concrete/carpet/grass 为低置信外推：[0.25–0.55]/[0.30–0.60]/[0.40–0.80]/
  [0.40–0.80]。
  [Ilmi et al. 2021 (IOP)](https://iopscience.iop.org/article/10.1088/1742-6596/2019/1/012008/pdf)
- **e**：没有找到玻璃杯–桌/地的一手 pair 测量。**低置信占位 [0.20,0.55]**（木面略窄
  [0.20,0.50]；软面 [0.05,0.30]）。玻璃球/玻璃–玻璃的 e 可以很高（约 0.94），但那是实心球；
  空心杯薄壁+可能破裂完全是另一回事。**不能把 0.94 当玻璃杯 e。**
- **破裂**（必须明说）：
  - MuJoCo rigid body 没有断裂，ENTIA 没有碎片/损伤状态；
  - 从桌高掉到瓷砖/玻璃/混凝土，真实玻璃杯可能直接碎；**本 pilot 的高 0.3–0.8 m 跌落只是
    数值 QA 压力测试，不是“玻璃摔不碎”的声明**；
  - **建议首版**：把玻璃杯列为“rigid glass proxy”，只生成**低能量、无破裂工况**（例如
    静置、轻推、低滑移），并在配置与数据卡写明 `breakage_modelled=false`；或直接从
    training/eval 里跳过，只做 OOD 示例。要真实碎裂 → 需另一个断裂/颗粒模型与新的状态表示，
    超出当前 ENTIA 能力。
- **半径/容量**：20–50 cl 的 r≈0.030–0.050 m，多数落在 schema 名义 half 域 `[0.05,0.6]` 之外
  （不是硬 clip；现有 domino 的 half_x≈0.035 也在外）。见 §5.1 的域检查：pilot 48 集里 34 集
  有至少 one half<0.05。

### 3.4 桌子（木 / 玻璃 / 金属 / 塑料）

桌子在 ENTIA 里应是 **static**：`mass=0` 写入 static（真实质量只作 metadata），
`mass` 不参与动力学。可用 **一张静态桌面 box** 放在 `top_height` 高度（与现有 `family_table` 一致）；
若要桌腿，可在 MuJoCo `parts` 中加，但 **ENTIA static 与 contact label 只看桌面主 primitive**。

**几何/质量（C 级产品例）**

| 例 | 尺寸 | 高 | 质量 | 来源 |
|---|---:|---:|---:|---|
| IKEA LISABO 餐桌（白蜡木贴面） | 140×78 cm | 74 cm | 19.19 kg（净） | [IKEA](https://www.ikea.com/hk/en/products/dining-tables-and-sets/dining-tables---folding-tables/lisabo-art-80365717) |
| IKEA LAGKAPTEN 桌板（白） | 120×60 cm，厚 3.4 cm | — | 8.76 kg | [IKEA](https://www.ikea.com/sa/en/p/lagkapten-table-top-white-10460666/) |
| IKEA ÄSPERÖD 玻璃茶几（仅作玻璃家具质量例） | 115×58 cm | 47 cm | 22.21 kg | [IKEA](https://www.ikea.com/es/gl/p/asperod-mesa-de-centro-negro-vidro-negro-00461888/) |

- 模板尺寸：`half_x`（半长）0.50–0.90 m、`half_y` 0.30–0.45 m、`top height` 0.70–0.78 m
  （餐桌/书桌高度）；`half_z`：木 0.008–0.020（全厚 16–40 mm）、玻璃 0.003–0.006、
  金属 0.001–0.010、塑料 0.010–0.020。**玻璃/金属/塑料的厚度与质量是粗略估计**
  （由厚度×面积×密度推导，E 级），不要当产品实测。
- 当前 `HALF_MAX=0.6` 不是硬截断：现有 furniture table half 已到 0.8；config 保留真实桌长所需
  0.90。若严格照采样域生成，可把长桌排除或后续扩域。
- **mass metadata**：木 8–25 kg、玻璃 10–30、金属 10–40、塑料 5–25 kg；均 static mass=0，
  无动力学用途（仅用于元数据/未来动态化）。

**材料密度（构建质量估计）**

| 材料 | 密度 | 来源 |
|---|---:|---|
| 钠钙浮法玻璃 | 2.5×10³ kg/m³ | [Pilkington Optiwhite datasheet](http://www.pgo.com/pdf/Pilkington_Optiwhite_Float.pdf) |
| 木（红橡/白松，12% MC） | 约 630 / 350 kg/m³ | USDA Wood Handbook（FPL-GTR-190 Table 5–3a，SG 0.63 / 0.35）[PDF](https://owic.oregonstate.edu/sites/default/files/pubs/Wood%20Handbook%20Centennial%20Edition.pdf)，现行版 [FPL-GTR-282](https://research.fs.usda.gov/treesearch/62200) |
| ABS | 1.04 g/cm³ | [SABIC LNP COLORCOMP A1000F](https://materialfinder.sabic-specialties.com/document-download/867948dd-98bb-ea11-8103-c81318e981df) |
| PP | 0.900 g/cm³ | [ExxonMobil Exceed PP1605](https://www.exxonmobilchemical.com/en/chemicals/webapi/dps/v1/datasheets/150000100975/0/en) |
| 铝 6060 | 2.70 g/cm³ | [Hydro datasheet](https://prod2.hydroaluminiumdesign.com/globalassets/08-about-hydro/hydro-worldwide/austria/nenzing/alloy-data-sheets/hydro-en-aw-6060.pdf) |
| 奥氏体不锈钢 | ~8000 kg/m³ | [Sci. Rep. 2025 Table 1](https://www.nature.com/articles/s41598-025-99633-1/tables/1)；常用范围 7800–8000 |
| 水（25 °C） | ≈997 kg/m³ | [USGS](https://www.usgs.gov/special-topics/water-science-school/science/water-density) |

**摩擦**（pair；桌面用与地板相同材质的列）
- 直接用 IOP 2021 的干/清洁小方块结果作锚：
  - 木面（行 Wood；列依次为 load base = 木/铝/玻璃/亚克力）：动 μ **0.345 / 0.323 / 0.254 / 0.285**
    （静 μ 0.564 / 0.420 / 0.518 / 0.429）
  - 玻璃面（行 Glass）：木 0.235、铝 0.279、玻璃 0.195、亚克力 0.202
    （静 0.341 / 0.304 / 0.301 / 0.411）
  - 铝面（行 Aluminium）：木 0.248、铝 0.280、玻璃 0.204、亚克力 0.242
    （静 0.368 / 0.371 / 0.342 / 0.369）
  - 亚克力面（行 Acrylic）：木 0.283、铝 0.266、玻璃 0.215、亚克力 0.250
    （静 0.411 / 0.396 / 0.358 / 0.432）
  - 这些是**小型平板块在 30° 斜面上的运动摩擦**；对真实桌面/杯体只能作为量级与相对排序。
- config 对桌面材质的 μ 就是 `pair_friction` 的对应列（例如玻璃杯–木桌 [0.20,0.55]、
  玻璃杯–玻璃桌 [0.15,0.40]）；**table e** 用物体的 `restitution.by_surface`（木/玻璃/金属/塑料）。
  桌面 e 本身没有独立测量 → 低置信；对球类也建议只在同类材质上延用官方/草地值。
- 注意：**桌子的质量不是 dynamics 参数**；不能从 class 直接“推出”桌面摩擦—它还是 pair 值。
  桌子顶面材质会改变 μ/e，但当前 static friction=0 的生成约定下，这个信息只通过动态体 scalar 进入。

### 3.5 地板（木 / 瓷砖 / 混凝土 / 地毯 / 草地）

v1 用当前 `GROUND_HALF=(15,15,0.05)`、顶面 z=0 的静态 box；表面材质只是采样 context，
**ground friction 仍 0**（pair μ 写在动态物体上，§1.2）。下方是 config 采用的粗先验：
详细按 object material 的格子见 `configs/physics_priors.json` 的 `pair_friction.rows`。

| 地面 | 主要证据 | μ 先验 | e 先验（按物体） | 备注 |
|---|---|---|---|---|
| **木**（室内硬木/木地板） | IOP 木面小方块测量（动 0.254–0.345）；篮球官方 bounce 1.8 m 落木地板→e 0.748–0.817 | 玻璃 0.20–0.55、塑料 0.20–0.45、球类 0.45–0.80、砖 0.50–0.80 | 篮球 0.748–0.817（高）；足球 0.70–0.88 低；其它低 | 最可信的“室内 ball–floor”场景 |
| **瓷砖** | 无 object–tile 一手 μ；ANSI A326.3 只给鞋–砖湿 DCOF≥0.42（仅背景，非物体） | 玻璃 0.25–0.55、球 0.45–0.80、其它 0.25–0.80 | 低置信占位（球 0.70–0.88；玻璃 0.20–0.55） | **干/湿必须分开**；未建湿面模板 |
| **混凝土** | Engineering ToolBox 橡胶–干混凝土 动 0.6–0.85；其余不足 | 球 0.55–0.85、玻璃 0.30–0.60、其它 0.30–0.80 | 低置信占位 | 湿混凝土可低至 0.45–0.75（工程表） |
| **地毯** | 没有可用 object–carpet 一手数值；软/可压缩，现有刚体地板无法表达其大阻尼、压痕、滚动阻力 | 全部为**低置信占位**：0.40–0.90 | 低（球 0.05–0.30） | 只建议做定性 OOD，不要当定量真值 |
| **草地**（天然草） | 足球–天然草 COR 56–76%（Thomas 2024）；FIFA 人工草回弹 0.60–1.00 m / ball roll 4–10 m（仅人工草可比） | 球 0.40–0.90（低）；其它 0.40–0.80（低） | 足球 **0.56–0.76**（中）；其它低 | 草是软/硬/各向异性表面；MuJoCo 不能表达草叶/球痕/滚动阻力 |
| 人工草（未纳入 v1，可扩展） | FIFA 2024：回弹 0.60–0.85/1.00 m → e 0.55–0.71；ball roll 4–10 m | 同草（低） | 足球 0.55–0.71（中） | 应作单独 `floor_turf`，别与天然草混；加滚动阻力前别声称准确 |

- 湿面（雨、清洁剂、油）会把 μ 显著降低；FIFA 与天然草研究都显示湿度影响 e/roll。
  v1 config 全部是 **dry-clean** 先验；wet 需要单独测，不得默默套用。
- `pair_friction` 表给的是**干、清洁、室温**的滑动系数先验；标了 `confidence` 和
  `note`。所谓 “wood” 的地板与 “table_wood” 桌面共用一个 material 列，意味着桌面与地板
  μ/e 一样——这是便利假设，也是误差来源；真正落地应按“木地板/木桌面”分别测。

### 3.6 可选扩展（low confidence，仅为 v1 之外的候选）

| 模板 | 几何 | mass 先验 | 备注 |
|---|---|---|---|
| `book` | box half：x 0.09–0.15、y 0.06–0.105、z 0.004–0.018 m | 0.25–1.80 kg（推导） | A4=210×297 mm（[ISO 216:2007](https://www.iso.org/standard/36631.html)）；80 g/m² A4 单张≈5.0 g，300 张≈1.5 kg。**未称重**；纸/封面形变，不是 rigid。 |
| `brick` | box half = (0.12, 0.0575, 0.0265) m | 2.0–2.7 kg（粗） | 公称 240×115×53 mm（[GB/T 5101-2017](https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=B441112C24A2CE234AD7F5EC8217D7A7)）→体积 1.4628e-3 m³ × 1600–1800 → 2.34–2.63 kg；密度来源不足，需核实。**会碎/掉角**，当前不模拟。 |
| `plastic_cup` | cylinder r 0.030–0.040 m、h 0.08–0.12 m，hollow proxy | 0.020–0.06 kg（粗推导） | PP 密度 0.900；薄壁 0.5–1.5 mm→10–40 g；**低于 `MASS_MIN=0.1`**（pilot 5/5 出域）。要保留需扩域或放弃。 |

这三个的 friction/e 全都只是材质行 extrapolation（`paper`、`fired_clay`、`plastic_rigid`，
见 config），不建议第一轮就作为主训练分布。

### 3.7 材料密度汇总（用于从尺寸推质量）

见 §3.4 表：玻璃 2500、木 350–630、ABS 1040、PP 900、铝 2700、不锈钢 ~8000 kg/m³。
工程近似：`mass = ρ × volume`；但空心产品（杯、桌板、球）必须用**实测产品重量**优先，
密度×外包体积会高估，这些推导值在 config 中都标 `confidence=low` 并写明 formula。

### 3.8 关于摩擦/恢复系数的来源强弱（直说）

- 最强：球的官方 bounce 测试（篮球 1.8 m、足球 2.0 m）；半硬表面（木地板）篮球 e。
- 中强：IOP 2021 的干平板材料摩擦（小尺寸、低速、室温），仅用于 glass/acrylic/wood/metal 的组合；
  Thomas 2024 天然草 COR（摘要，倾斜撞击）。
- 中弱：FIFA 人工草回弹/ball roll（规范值但足协测试条件、不是任意场地）；IKEA 产品重量/尺寸。
- 弱（明确占位）：object–tile/concrete/carpet/grass 的 μ、玻璃/砖/书/塑料杯的 e、
  所有 non-ball 的 e、所有 rolling resistance 的 MuJoCo 表达。
- **没有**用“某博客/某问答”作唯一来源；唯一 D 级是 Engineering ToolBox 的二手汇编，
  只用于 rubber–concrete、brick–wood 等量级锚，均已标低置信。

---

## 4. Class → `(shape, half, mass, friction, restitution, damping)` → MuJoCo

### 4.1 映射规则（已编码进 config，可直接按此写 sampler）

1. **选模板**：从 YOLO class（或场景目标）选 `objects[name]`；选一个 surface（floor 或 table top）。
2. **几何**：按模板 `shape` 采样：
   - sphere：`r ← radius_m`，`half=(r,r,r)`；
   - cylinder：`r ← radius_m`、`h ← height_m`，`half=(r,r,h/2)`；
   - box：`half ← half_m.x/y/z`。
3. **mass**：`mass ← mass range`（空杯/空球）。玻璃可另选 `fill_state=filled`，加
   `capacity_mL/1000 × 0.997 kg`（§3.3）；不要用单一 glass 质量涵盖空/满。
4. **pair friction**：`μ ← pair_friction[object.contact_material][surface.material]`；
   **写进动态物体 `EntitySpec.friction`**；地面/桌面 friction 保持 0 → 有效 μ 就是 pair 值。
5. **e**：`e ← object.restitution.by_surface[surface.material]`（不是 class 单值）；
   `EntitySpec.restitution` 用该值。
6. **damping**：全 0（死通道，§1.4）。
7. **type/位置**：物体 dynamic；floor/table static、`mass=0`，table 的 top 高度从
   `placement.top_height_m` 采；floor 顶面 z=0（`GROUND_HALF=(15,15,0.05)`）。
8. **组装**：`EntitySpec` → `SceneSpec` → `MujocoBackend().rollout` → `factory.qa.check`；
   类标签如需留痕，写 sidecar（不进 15 维 static）。

**不要**：把 object μ 和 surface μ 分别独立采样再平均；用同一个 glass 模板混 20/35/50 cl；
用“篮球类”覆盖所有球类；把 rolling friction 当 μ；把 e 当全速度常量。

### 4.2 class label 要不要/怎么进 schema

| 方案 | 做法 | 现状可行性 |
|---|---|---|
| **A. class 只作采样键（推荐先做）** | 不改 schema；class → 采样 `shape/half/mass/μ/e` → 填现有 static 15 维；class id 可写 sidecar（如逐 entity `template_id`），不参与 `forward` | **可立即做**，不重训；ENTIA 只看到数值，类信息通过参数分布间接进入 |
| **B. class one-hot 进 static** | `STATIC_DIM 15→15+C`，`entity_in` 36→36+C；schema 1.1→1.2；需 class 标签数据、重训、改所有 slice/checkpoint 加载 | 当前语料**无 class**，且 physical 参数与 shape 独立采样 → 必须**重新生成 class-conditioned 数据**，否则 class 是可被记住的噪声 |
| **C. class embedding 拼 token** | `nn.Embedding(C+1,d_c)`、`entity_in 36+d_c`、UNK/class-dropout | 同 B，成本最高；需 leave-one-class-out 才能声称泛化 |
| **D. class-conditioned prior head** | 辅助网络由 class 预测 static 均值/方差；ENTIA 仍吃数值 | 同 B；单独做先验不确定度，未来再说 |

**建议**：先 A。先证明“(a) class-conditioned 数据能生成并过 QA”和 “(b) 用 class 先验 static
相对真值 static 的 ENTIA 误差仍在门限内”（§5），再决定 B/C。
如果未来做 B/C：类词表/未知类、class dropout、leave-one-class-out 必须一起设计；
**不要只在旧数据上贴 class 标签**，因为旧数据 class 与物理独立（`scenes._body`），
网络只会学到零信号或 shortcut。
如果要把 class 标签写进数据：建议新增**独立 sidecar**（例如 raw npz 额外 `template_id` 字段或
每集 json），先不动 `static` 的 15 维；shard pack/`dataset` 的键是白名单，需要单独改读取端。

### 4.3 这些量必须靠交互/传感器，class 先验不够

| 量 | class 先验能给的 | 必须辨识/测量的原因 | 最小辨识办法 |
|---|---|---|---|
| 实例 mass | 范围（篮球 567–650 g 等） | 充装/材质/磨损/模型差异；玻璃空/满差 2–3×；F=ma 中无 action 时 F 与 m 不可分 | 称重；或已知力 F + 加速度 a → m=F/a |
| 实例 friction | pair 典型范围 | 表面清洁/湿度/温度/磨损、法向应力、μs/μk；地面与物体不能分开 | 斜面起滑 tanθ（μs）；拖拽/滑动测 μk；推传感器 |
| 恢复系数 e | 特定速度/地面的规范值 | e(v, 表面, 温度, 球压, 多次撞击)；空心杯/砖还会破 | 落球：测 v_in/v_out 或同参考点高度比 `e=sqrt(h_out/h_in)`（注意测量基准） |
| damage/断裂 | **无** | 碎裂是另一个物理过程 | 需要断裂/颗粒模型 + 新状态；当前做不了 |
| 惯量/质心 | 由 shape/mass 推的粗略值 | 空心壳 vs 实心（球 ×1.67、杯 2–3.5×）；装水后 COM 变 | 摆/转台实验或 CAD/网格；**当前 ENTIA 无字段** |
| 阻尼 | 无信息（数据全 0） | 后端未实现 damping；必须后端+重训 | 自由衰减/旋转衰减拟合；先验证 backend 生效 |
| 滚动阻力 | 无（未建模） | 足球–草、篮球滚动；不等于滑动 μ | 斜坡滚动/ball roll；需在 MuJoCo 加 rolling resistance 或角阻尼项 |
| 球压/温度/湿度 | 规则只给 range（足球气压 0.6–1.1 atm） | 影响 e/滚动；目前不能作为输入 | 压力表/温湿度；先做工况分层而非当连续输入 |
| action / contact | **完全不来自 class** | 需要执行器日志/力传感器；contact 是 3D 几何 | 记录每帧 F/T；pose+几何生成 contact label（非输入） |

**当 class 先验不够**：空/满玻璃杯；不同容量被混为一类；球压不同/没充气；湿滑地面；
地毯/草地/沙地；未知品牌材料；高能跌落（碎）；有持续外力但 action 未知；多物体互撞 pair 变化；
需要惯性/旋转行为时。遇到这些 → 加交互实验/传感器，或至少显式分层采样并保留宽不确定度。

---

## 5. 最小验证

### 5.1 本轮 48 集生成 QA 探针（实跑）

脚本：`_scratch/physics_priors_pilot.py`（读 config，用现有 `vwmodel.factory.spec`、
`MujocoBackend`、`factory.qa.check`；`$env:VWMODEL_SCHEMA="1.1"`、128 帧 @60 Hz、重力 -9.81、
seed base 20261220；**只改 `_scratch/`**）。结果：
`_scratch/physics_priors_pilot_results.json`。

设计：
- **A. drop**：8 个 object template（5 核心 + 3 扩展）× 5 个 floor = **40 集**；
  从 floor 上方 0.3–0.8 m 高处落下，无 action。
- **B. table**：4 个 table template × 2 个 object（`glass_cup_medium`, `basketball`）= **8 集**；
  object 从桌面（top 0.70–0.78 m）上方 0.15–0.35 m 落下；无 action。

**结果（现有 `qa.check`）**：

| 统计 | 值 |
|---|---:|
| 生成/接受 | **48 / 48（100%）** |
| drop / table | 40/40 / 8/8 |
| 每 object class | 5–9 集、全部 100% |
| 每 surface | 8/8（floor）、2/2（table） |
| vmax | 1.78–3.90 m/s（上限阈值 60） |
| max penetration | 0.0184 m（阈值 0.15） |
| init_overlap | 全部 0（阈值要求 0） |
| mask_frac min | 1.00（阈值 0.95） |
| displacement | 0.176–0.835 m（最小 alive 0.02） |

**额外域检查（自己加的，不是 `qa.check`）：**

- friction、restitution 在 schema 域内：48/48；轨迹有限 48/48；
- **mass 在名义域 [0.1,20]：43/48**。5 个失败全是 `plastic_cup` 采样（0.031–0.055 kg < 0.1）→
  这是可选扩展，若保留需扩 `MASS_MIN`/抬高质量或不做；
- **至少一个 half<0.05（名义采样域下限）：34/48**。其中所有 `glass_cup_*`（19 集）、
  `book`（5）、`brick`（5）、`plastic_cup`（5）；ball 正常。
  `build_static` 不 clip half（现有 domino half=0.035 已经如此），但真实玻璃杯半径 0.03–0.047
  会落在训练分布的低尾/外；**别以为 `HALF_MIN=0.05` 会拦住它**。若要严格域内，只能把 glass
  放大/改用 box 或扩域+重训。
- **QA 通过 ≠ 真实合理**：`qa.check` 只看速度太大、穿地、全死、mask、初始 overlap；它不检查
  摩擦/e 是否真实、是否会碎、能量是否合理、接触力、惯量是否正确。我们的 0.3–0.8 m glass
  drop 也只是生成稳定性压力测试，**对真实玻璃“会不会碎”没有声明**。
- 这是“小规模 **生成** QA”，不是 ENTIA 训练/评测，样本 48 很小（每模板 5–9 集）。
- 无 action → 未验证 mass 在 action 条件下的可辨识/敏感性；未测多物体互撞。

### 5.2 引用已有 ENTIA 灵敏度探针（`YOLO_TO_ENTIA.md` §3.3）

**不是本次重跑，也不是 YOLO 实验**：在 frozen 72 集 × 3 窗口、初始帧扰动、同一
`runs/loop/best_v12/ckpt_final.pt`、stride=2 下；GT 未来不变，比较 MPJPE。基线
`h6/h24/h60/h120 = 0.345 / 2.481 / 10.636 / 22.968 cm`；审计 102 集 h60=13.453 cm。

| 扰动（初始帧 static） | h60 (cm) | Δh60 | 备注 |
|---|---:|---:|---|
| baseline | 10.636 | — | frozen 72 |
| mass ×1.5 | 10.832 | +0.19 | 平均 |
| mass ×2.0 | 11.211 | +0.57 | 平均；**scatter 11.38→13.68 (+2.30)**，stack 3.24→4.15 (+0.91)，collision 6.73→6.91 |
| friction +0.10 | 10.739 | +0.10 | |
| friction +0.20 | 10.908 | +0.27 | |
| friction +0.30 | 11.108 | +0.47 | scatter 11.38→12.49 (+1.11)，stack 3.24→4.04 (+0.80)，ramp 8.40→9.01 (+0.61) |
| restitution ×2.0 | 10.676 | +0.04 | 当前 ckpt/配置下几乎不敏感 |
| 组合“乐观” | 10.962 | +0.33 | 定义见原文 |
| 组合“现实” | 11.549 | +0.91 | **+8.6%**，与 stride-2 改进同量级 |
| 组合“悲观” | 13.334 | +2.70 | +25% |

**怎么用它来读 class 先验误差**（粗算，不是实测映射）：

- **篮球 mass**：0.567–0.650 kg 相对中心 0.608 kg 约 **±7%**，远小于 ×1.5/×2 扰动；
  按探针的 mass 曲线，预期 h60 均值影响 <0.1 cm（没有 action 的族几乎为 0）。
- **足球 mass**：±4.7% → 更小。
- **玻璃杯**：若把 20–50 cl 合成一个类，空杯质量 0.14–0.50 kg 的极差≈**3.6×**；加“空/满”再加
  0.2–0.5 kg，可到 ×2–4 → 落在 mass×2 甚至更大档（平均 +0.57 cm；scatter +2.3 cm 量级）。
  **所以必须按容量分模板 + 标空/满**；否则 class prior 不可用。
- **friction**：篮球–木地板 0.45–0.80 的宽度 0.35 ≈ +0.3 扰动；若真值在 0.45 而你用 0.75，
  Δh60 大约在 +0.3–0.5 cm（scatter 可达约 +1.1 cm）。玻璃–木 0.20–0.45 宽度 0.25，同理。
  **地面材质用错**（木→瓷砖→混凝土→地毯，pair range 可移 0.2–0.4）也是 friction 档；
  当前探针没测 floor-change，属推断。
- **restitution**：篮球木面 e 的先验宽度 0.748–0.817≈±0.035；探针 ×2 才 +0.04 cm，
  说明**在这个 checkpoint 的平均 h60 上 e 不是主矛盾**。但这不是“e 不重要”：该探针的
  e 受显式冲量/训练域/单初始扰动限制；换成高弹跳单球、碰撞结果或检测 contact timing 时，
  e 会影响单次反弹高度与相位。**不能用探针小就故意把 e 乱填**。
- **table 材质质量不影响动力学**（static mass=0）；桌面几何（高度/厚度）与地面一样改变
  支撑/接触，当前探针没测，需自己的 E6-style 对照。
- 探针限制：只动初始帧（非每步重估）、只用 frozen 6 族、一个 checkpoint、没有 YOLO/图像；
  不能把这些数当“YOLO 端到端”误差，也不能把单条件相加当组合。
- 探针基线相对审计 13.453 差 ~25%；所以“先验误差”的目标应更保守，建议沿用原报告的
  gate：Δh60 ≤ +1.0 cm 且 ≤+10%，单族不超 +20%/+2 cm（`YOLO_TO_ENTIA.md` §5.5，阈值是建议）。

### 5.3 建议的下一步 E6（尚未跑；本轮只做生成 QA）

1. **数据**：先按 v1 的核心 5 个动态类 × 相关 surface 生成小规模 class-conditioned 集
   （例如每 class × 3 family × 100–200 集；加 3D action 只在需要检验 mass 时），
   每实体记 template id sidecar；从同一 `SceneSpec` 同时留一份“GT static”。
2. **E6（隔离先验误差）**：用同一 checkpoint，GT 状态 + class-prior static（可重复采多个 prior
   样本），与 GT static 基线比 h60/h24/h6/contact F1/按族；这是对“class 先验 vs 真值”的直接回答。
   - 若训了新 class-conditioned ckpt，再做 E7（估计状态+prior static）与 E8（交互后验）。
3. **对照**：训练数据如果本身由 prior 采样，则“prior 采样值”就是该数据的 GT；
   但**不要只报这一种**：必须额外测“真值静态参数未被 prior 覆盖”的 OOD 实例，
   以及同 class 不同质量的 holdout pair（检验是否只是记住了先验中心）。
4. **门限（建议，非实测结论）**：沿用 G3/G4：mass 相对误差 ≤25%、μ/e 绝对误差 ≤0.1；
   Δh60 ≤+1 cm/+10%，单族 +20%/+2cm；contact F1 下降 ≤0.03（`YOLO_TO_ENTIA.md` §5.5）。

### 5.4 何时 class 先验不够——要触发交互辨识

- 玻璃杯空/满、容量未知 → mass/惯量/质心不唯一（§3.3）；
- 湿/脏/打蜡地板、地毯/草地、不同温度 → μ/e 大幅偏离干整洁先验；
- 球压不足/过充、球磨损、不同品牌 → e/bounce 改变；
- 需要真实碎裂、塑料变形、海绵/软物 → 当前模型完全不能；
- 同 class 同尺寸但重量差大（例如杯子壁厚）→ 只有称重/推拉实验能分；
- 需要滚动行为（足球–草、篮球滚地）→ rolling resistance 未建模，μ 不够；
- 有持续外力但 action 未知 → mass 与 F 不可分；
- 未知/开放词汇类别 → class prior 无定义；不要硬套到最像的类。

**最小交互测量**：已知力 F + 拟合 a → m；斜面起滑角 → μs；匀速拖拽力 → μk；
已知高度跌落多次（高速摄影/声音）→ e；自由衰减 → damping；刚性/质量/尺寸用手称/卡尺；
3D 姿态/尺寸用 RGB-D/多视角/拟合。**这就是 class prior 与 truth 的边界。**

---

## 6. 推荐与使用边界（可执行清单）

1. **拿 `configs/physics_priors.json` 直接采样前先读 `meta.status` 与 `confidence`**：它是
   draft/prior，不是 ground truth；把每次采样的 `template`、参数、种子、surface 写入每集 meta。
2. **模板数建议**：
   - 先落 **5 个高置信 object 类**（basketball, soccer_ball, glass_cup_small/medium/large）
     + **9 个 surface context**（4 table + 5 floor）= **14 核心模板**；
   - 再加 `book`, `brick`, `plastic_cup`（low confidence）→ **17**；本轮 QA pilot 已跑过
     这 8 个 object template × 9 surface。
   - 不建议第一轮把 20–50 cl、空/满合并成单一 `glass_cup`；也不建议只用 1 个 generic `ball`。
3. **先不改 schema**（方案 A）：class 只作采样键；如要留 class 标注用 sidecar；未来若有
   class-conditioned 数据 + E6 证明收益，再考虑 one-hot/embedding（B/C）并重训。
4. **pair 摩擦的落地**：用 config 的 `pair_friction.rows[contact_material].ranges[surface.material]`
   采样，写动态体 `friction`（ground 0）；**不要**平均 object/surface μ。若要在地面 static 里
   暴露材质，改 ground friction 并做重训对照，别悄悄改默认。
5. **ground truth/公平对照**：训练 class-conditioned 数据时，每集保存 GT static 与所用
   template id；报告只给“prior static 输入”的分数（E6）并做 leave-one-class-out。
6. **玻璃/砖**：显式标 `breakage_modelled=false`。若坚持玻璃，只做低能量 rigid proxy；
   不要把它们的高能跌落当作真实动力学/碎裂训练。要断裂，另立项。
7. **damping**：保持 0；若要支持，先改 `build_xml` 写 damping 并 A/B 验证（120–200 集），
   重生成+重训后再引入 class damping prior。不要只在 config 里填一个“看起来对”的数。
8. **action**：当前 +x 稀疏会限制 mass prior 的效果；若要让 mass 先验有意义，可在后续加的
   class-conditioned 数据里同时加 3D/多体/变幅 action（单列控制实验）。
9. **校准计划**：先用最简单可测的 pair（篮球–木、足球–自然草、玻璃杯–木/瓷砖）做小规模
   落球/斜面实验，把 `confidence=low` 的格子换成实测；每类至少做 mass、μ、e 的 holdout。
10. **报告口径**：任何结果同时报 frozen 与 17 族 audit、按族；不要只报均值（探针已显示族差异大）。

---

## 7. 来源（核实 URL）

所有 URL 在 2026-12-20 打开/下载核对；来源全文与提取文本在 `_scratch/priors_sources/`。
完整机器可读的 source register（含用于哪些字段）在 `configs/physics_priors.json → sources`。

**官方规则 / 标准 / 测试手册**

- FIBA Official Basketball Rules 2024（规则正文）：
  <https://assets.fiba.basketball/image/upload/documents-corporate-fiba-official-rules-2024-v10a.pdf>
  · 入口 <https://about.fiba.basketball/en/our-sport/official-basketball-rules>
- FIBA Official Basketball Rules 2024 — **Basketball Equipment**（size 7 表、1.8 m bounce）：
  <https://assets.fiba.basketball/image/upload/documents-corporate-fiba-official-rules-2024-official-basketball-rules-and-basketball-equipment.pdf>
- CSD (España) NIDE 2024 — BLC Baloncesto（749–780 mm/567–650 g 宽口径、底→顶 bounce）：
  <https://www.csd.gob.es/sites/default/files/media/files/2024-09/BLC_BALONCESTO_2024.PDF>
- IFAB Laws of the Game 2025/26 — Law 2 The Ball：
  <https://theifab.com/laws/latest/the-ball/> ·
  <https://www.thefa.com/-/media/files/thefaportal/governance-docs/laws-of-the-game/2025-26/law-2---the-ball.ashx>
- FIFA Quality Programme for Footballs — Testing Manual 2018（2.00 m drop、135–155/125–155 cm）：
  <https://digitalhub.fifa.com/m/4e93a32cd03542cf/original/testing-manual-fifa-quality-programme-for-footballs-2018.pdf>
- FIFA Quality Programme for Football Turf — Test Manual I: Test Methods, April 2024（2.00 m、1.000 m ramp）：
  <https://digitalhub.fifa.com/m/7cfc3106515eb3e2/original/FIFA-Quality-Programme-for-Football-Turf-Test-Manual-I-Test-Methods-April-2024-edition.pdf>
- FIFA Quality Programme for Football Turf — Test Manual II: Test Requirements, April 2024, Table 4：
  <https://digitalhub.fifa.com/m/44e19efa8822f5e/original/FIFA-quality-programme-for-football-turf-Test-Manual-II-Test-requirements-April-2024-edition.pdf>
- MuJoCo Modeling — Contact parameters（friction 逐项 max / option fricmix / priority）：
  <https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters>
- ISO 216:2007（A4 210×297 mm）：<https://www.iso.org/standard/36631.html>
- GB/T 5101-2017 烧结普通砖：<https://openstd.samr.gov.cn/bzgk/std/newGbInfo?hcno=B441112C24A2CE234AD7F5EC8217D7A7>
- ANSI A326.3 DCOF FAQ（**仅背景**：鞋–瓷砖湿 DCOF≥0.42，非 object–tile）：
  <https://tcnatile.com/dynamic-coefficient-of-friction-frequently-asked-questions/>

**论文 / 手册 / 产品规格**

- Ilmi, Susila & Iswanto (2021), J. Phys.: Conf. Ser. 2019 012008（Table 3 kinetic / Table 5 static）：
  <https://iopscience.iop.org/article/10.1088/1742-6596/2019/1/012008/pdf> · DOI 10.1088/1742-6596/2019/1/012008
- Thomas (2024), University of Tennessee MS thesis（天然草倾斜 COR 56–76%，仅摘要可得）：
  <https://trace.tennessee.edu/entities/publication/2ae24bec-7464-40d9-ba50-18f611c3b24f>
- USDA Forest Products Laboratory, Wood Handbook (Centennial, FPL-GTR-190)：
  <https://owic.oregonstate.edu/sites/default/files/pubs/Wood%20Handbook%20Centennial%20Edition.pdf>
  · 现行 FPL-GTR-282 入口：<https://research.fs.usda.gov/treesearch/62200>
- Pilkington Optiwhite Float 技术数据（玻璃 2.5×10³ kg/m³）：
  <http://www.pgo.com/pdf/Pilkington_Optiwhite_Float.pdf>
- SABIC LNP COLORCOMP A1000F ABS（1.04 g/cm³）：
  <https://materialfinder.sabic-specialties.com/document-download/867948dd-98bb-ea11-8103-c81318e981df>
- ExxonMobil Exceed PP1605（0.900 g/cm³）：
  <https://www.exxonmobilchemical.com/en/chemicals/webapi/dps/v1/datasheets/150000100975/0/en>
- Hydro EN AW-6060（2.70 g/cm³）：
  <https://prod2.hydroaluminiumdesign.com/globalassets/08-about-hydro/hydro-worldwide/austria/nenzing/alloy-data-sheets/hydro-en-aw-6060.pdf>
- Scientific Reports (2025) Table 1（奥氏体不锈钢 8000 kg/m³）：
  <https://www.nature.com/articles/s41598-025-99633-1/tables/1>
- USGS Water Science School — Water density：<https://www.usgs.gov/special-topics/water-science-school/science/water-density>
- The Engineering ToolBox — Friction coefficients（**二手汇编，D 级**）：
  <https://www.engineeringtoolbox.com/friction-coefficients-d_778.html>

**IKEA 产品页（C 级产品规格，非物理实验）**
[POKAL 35cl](https://www.ikea.com/ca/en/p/pokal-glass-clear-glass-10270478/) ·
[LODRÄT 50cl](https://www.ikea.com/es/gl/p/lodrat-vaso-de-cervexa-vidro-incoloro-50209337/) ·
[VARDAGEN 20cl](https://www.ikea.com/tw/en/products/glassware/drinking-glasses/vardagen-art-40286915) ·
[IKEA 365+ 20cl](https://www.ikea.com/es/ca/p/ikea-365-got-vidre-incolor-50278359/) ·
[VARDAGEN 31cl](https://www.ikea.co.id/en/products/glassware/drinking-glasses/vardagen-art-70567594) ·
[PILLERSTARR 30cl](https://www.ikea.cn/cn/zh/p/pillerstarr-pi-le-si-ta-bei-zi-30597343/) ·
[LISABO 餐桌](https://www.ikea.com/hk/en/products/dining-tables-and-sets/dining-tables---folding-tables/lisabo-art-80365717) ·
[LAGKAPTEN 桌板](https://www.ikea.com/sa/en/p/lagkapten-table-top-white-10460666/) ·
[ÄSPERÖD 玻璃茶几](https://www.ikea.com/es/gl/p/asperod-mesa-de-centro-negro-vidro-negro-00461888/)

**本地只读证据（未改 `vwmodel/`）**

- `vwmodel/schema.py:15-16,24,28-47,82-87,100-121` — 15 维 static、域、clip、normalization。
- `vwmodel/factory/scenes.py:19-20,35-41,44-69` — ground friction 0、`_body` 独立随机采样。
- `vwmodel/factory/backends/mujoco_backend.py:58-97,100-136,218-244` — XML friction `f 0.005 0.0001`、
  `condim=3`、显式 `_restitution_pass`、static 打包。
- `runs/DATA_SOURCES_2026-12-20.md:56-62` — damping 全 0、action 全 +x、sparse、0.12% 非零；
  `:29-37` static/action 合同。
- `YOLO_TO_ENTIA.md` §1.1–1.2 / §4 / §5.3–5.5 — 18 族/94,534 集/无 class、方案 A–E、
  初始帧敏感度与 E6 建议。
- `_scratch/yolo_sensitivity_probe.json`, `_scratch/yolo_sensitivity_byfam.json` —
  §5.2 的数字（本次只读引用）。
- 本轮：`_scratch/build_physics_priors_config.py`、`_scratch/physics_priors_pilot.py`、
  `_scratch/physics_priors_pilot_results.json`、`_scratch/priors_sources/`（PDF/提取文本）。

---

## 8. 复现

```powershell
# 只读生产代码；写 _scratch/ configs/ runs/
$env:VWMODEL_SCHEMA = "1.1"
$env:PYTHONPATH = (Get-Location).Path
.\.venv\Scripts\python.exe _scratch\build_physics_priors_config.py
.\.venv\Scripts\python.exe _scratch\physics_priors_pilot.py
```

- 依赖：Python 3.11、numpy 2.4.6、mujoco 4.0.0（`.venv` 现有）；不联网。
- `configs/physics_priors.json`：31 个 source 条目、8 个 object templates（5 core + 3 extension）、
  9 个 surface templates（4 table + 5 floor）、6×8 pair-friction 矩阵、
  8 个对象的 `by_surface` restitution 范围、`auxiliary_and_limitations`。
- 结果 JSON 里有每集 seed、采样参数、QA reasons/stats、域检查与失败条目，可逐条复核。
- 本次**没有**改 `vwmodel/`、**没有**训练、**没有**跑完整 ENTIA 评测；§5.2 的数字引用自
  `YOLO_TO_ENTIA.md` 的既有探针。下一步 E6 的完整验证需另开任务/数据。

---

### 附：单位推导小抄

- `r = C/(2π)`（C 周长，m）。
- 同参考点跌落：`e = sqrt(h_rebound / h_drop)`；若 drop 量到底、rebound 量到顶：
  `e = sqrt((H_top − r)/(H_drop_bottom + r))`。
- 换算：1 bar = 100 000 Pa；1 atm = 101 325 Pa；1 g/cm³ = 1000 kg/m³；1 L = 1e-3 m³。
- 薄壳球 `I=2/3 m r²` vs 实心球 `2/5 m r²`（×1.667）；薄壁圆柱 `I_z=mr²` vs 实心 `0.5 m r²`（×2）。
- 水上填：`m_fill≈0.997 kg/L × capacity_L`（25 °C 近似）；20/35/50 cl → 0.20/0.35/0.50 kg。
- rolling loss 的粗略折算：`h/L`，FIFA turf ball roll 中的 1.000 m 斜高 → 4–10 m
  → 0.10–0.25；**不是** Coulomb μ，也不是 MuJoCo 已有参数。

### 附：不确定/未做的事（诚实的边界）

- 未找到一手 object–tile / concrete / carpet / grass 的 μ 测量 → 低置信外推；
- 未找到玻璃杯/砖/书/塑料杯的 e 实测 → 占位；玻璃/砖高能破裂不在模型内；
- rolling resistance、ball pressure、temperature、wetness 全部不是 MuJoCo 当前可输入量；
- IKEA 是零售规格（尺寸/重量），不是实验室称重；玻璃半径有部分由容量/高度推得；
- 未跑 ENTIA E6；只做了 48 集生成 QA 与引用既有灵敏度探针；
- 所有 `confidence=low` 的值必须实测替换后才可用于对外“真实参数”声明。
