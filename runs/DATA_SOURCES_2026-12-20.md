# ENTIA 外部 MuJoCo 数据调研与“更多不同数据”落地方案

- 日期：2026-12-20
- 任务：task-3；范围：只读本地代码/数据，只写 `_scratch/` 与本报告；**未改 `vwmodel/` 生产代码、未训练、未接入任何外部数据**
- 核实方式：HuggingFace / GitHub / Zenodo 的 API 元数据 + README 全文 + 小样本下载实测。下载样本合计约 **136 MB**（最大单文件 68.2 MB：`Silicon23` 的 `ground_bounce.tar`），未下载任何大文件
- 本地口径：`data/shards_v11`（schema 1.1，94,534 集）+ `vwmodel/factory`、`vwmodel/data/shards.py`、`vwmodel/models/world_model.py`
- 图例：**★** = 已下载小样本逐字段核实；**○** = 已读 README / 官方文档 / 元数据核对；**△** = 只有元数据或二手信息、未能核实（不要据此直接接入）

---

## 0. 结论先行（TL;DR）

1. **截至 2026-12-20，没有找到可以“直接转成 ENTIA 训练样本”的公开外部 MuJoCo 数据集。**
   外部 MuJoCo 轨迹的绝对主流是**关节机器人 / 控制任务**的离线 RL / 模仿学习数据：D4RL、Minari、Meta-World、robomimic、MimicGen、LIBERO、RoboCasa、V-D4RL、RL Unplugged DMC、LocoMuJoCo、ManiSkill 等。它们的字段是 observation / action / reward / terminal（或扁平 `states`），**不是实体级 `pos/quat/linvel/angvel` + `static` 材料属性 + 6-D 外力 action + pair 级接触**；动作是关节扭矩 / OSC delta，也与 ENTIA 的“对单个刚体施加的 3-D 外力”语义不同。
2. **唯一核实到的“自由刚体 MuJoCo 轨迹集”** 是 HuggingFace 上的 [`Silicon23/mujoco-kinematics-probing`](https://huggingface.co/datasets/Silicon23/mujoco-kinematics-probing)（CC-BY-4.0，354 MB，10,000 clips × 1 个球，16 fps / 64 帧）。它确有 `pos/quat/lin_vel/ang_vel/contact 布尔/重力向量/质量/摩擦/恢复系数`，但**单物体、无 action、16 fps、球体对称**——只能做重力方向 / 弹跳的辅助评估，不能当主训练集。见 §2.2.A、§3.1。
3. **最实际的“更多更不同数据”路线是本地 MuJoCo 生成“新族 + 域随机化”**：v11 的多样性缺口非常明确——99.86% 的重力是 `(0,0,-9.81)`；阻尼通道恒 0；action 只在约 0.12% 的帧非零、且**全部只沿 +x**；静态支撑类（table/furniture/stairs/shelf/ledge）只占 9.5%；box 占 62% 的实体。这些几乎都能在 schema 1.1 内、不改网络结构地补。
4. **推荐顺序**：先做 12,000 集 pilot（seed 200,000,000 起，申请 15,000 以吸收 QA 拒绝；128 帧 / 60 fps；约 3.9 GB raw+shard；单进程约 30–35 分钟）→ 过 Go 判据 → 扩到 50,000 集（约 12.9 GB）。新数据放 `data/shards_v12`，**不覆盖 v11、不改 checkpoint 维度**。详见 §5.b、§6。
5. **不推荐**：直接下 100 GB 级机器人演示集来训练、像素/无状态集（V-D4RL）、NC-ND 的 LocoMuJoCo、把 Menagerie/ManiSkill 这类“模型/环境库”当数据、以及在没做 pilot 前先改 schema 1.2 加新形状。
6. 本次实测发现两个本地数据/生成器事实，后续做新数据前应先知悉：`build_xml` 完全没把 `lin_damp/ang_damp` 写进 MuJoCo（v11 该两列恒 0）；`manifest.json` 顶层 `backend: "blender"`、`physics.substeps: 10` 是旧管线的残留，与逐集 `meta_json`（`mujoco`、`substeps: 8`）不一致。见 §1.2。

---

## 1. 本地口径：ENTIA 到底需要什么样的数据

### 1.1 一条样本的合同（`vwmodel/schema.py`，v11 = schema 1.1）

| 数组 | shape | 含义 |
|---|---|---|
| `static` | `[N, 15]` | `log1p(mass)/log1p(20)`、friction、restitution、lin_damp/0.5、ang_damp/0.5、etype one-hot(3: dynamic/static/kinematic)、half(3)/16、shape one-hot(4: box/sphere/cylinder/capsule) |
| `pos` | `[T, N, 3]` | 世界坐标，米 |
| `quat` | `[T, N, 4]` | **wxyz** |
| `linvel` | `[T, N, 3]` | 世界坐标，m/s |
| `angvel` | `[T, N, 3]` | 世界坐标，rad/s（`mj_objectVelocity(..., flg_local=0)`） |
| `action` | `[T, N, 6]` | **只有 `0:3` 被后端写入**（`data.xfrc_applied[body, 0:3] = f`，N）；`3:6` 恒 0，没有扭矩 |
| `glob` | `[T, 7]` | `gravity/9.81`(3)、`dt*60`、`use_gravity`、`phase=(t+1)/T`、`n_frac=N/32` |
| `mask` | `[T, N]` | 出界（`|x|,|y|<14.5`、`z>-1.0`）时置 False |
| `contact` | **不落盘** | 训练时由 `pos/quat/static` 用**几何 SAT / 胶囊-球距离**现场算（`train/engine.py:25–44`、`factory/contact_label.py:155–229`），容差 2 cm，符号是“对 pair 是否接触”，不是 MuJoCo contact manifold |

**直接可训的判据**（本报告用）：
1) 每一帧、每一个 dynamic 实体都有 `pos/quat/linvel/angvel`；
2) 有可对齐的实体静态属性（至少 mass + 摩擦/恢复/形状，或可重算）；
3) 有与动力学因果对应的、**实体级外部作用**（力/冲量）action，且作用主体/时间窗可还原；
4) 接触可转成 pair 级标签（或可重算），并有实体 mask / 初始条件；
5) 时间基（dt、帧数）与 `glob` 合同一致，可对齐到 60 Hz / 128 帧。

外部数据只要缺 1) 或 3)，就只能做**辅助评估/预训练**，不能直接进现有训练配方。

### 1.2 v11 现状（本次全量/抽样核实）

- 规模：**94,534 集**、**185 个 shard**（`shard_00000…00184.npz`）、shard 合计 **15.25 GB**、`manifest.json` 29.5 MB；原始 `data/raw_v11` 有 94,535 个 `ep_*.npz`、合计 **9.13 GB**（比 shard 集数多 1，疑似历史残留）。每集 **128 帧 @ 60 fps**、`dt=1/480`（substeps 8）；`n_max=32`，`n_ent` 3–29（均值 9.06，中位 9）。
- 17 族计数（`manifest.json`，按数量降序）：
  `stack 8385, scatter 8309, pile 8111, ramp 8062, domino 7987, billiards 7843, bowling 7705, gap 7626, collision 7346, avalanche 6867, freefall 6571, table 5356, furniture 1593, counterfactual 783, shelf 744, stairs 728, ledge 518`。
  - 静态支撑族（table+furniture+stairs+shelf+ledge）= **8,939 集 = 9.46%**；`counterfactual` 只有 783 集；`furniture 1593 / shelf 744 / stairs 728 / ledge 518` 都偏少。
- 形状（全量 static one-hot，按 entity 计）：**box 530,420（61.9%）、sphere 154,488（18.0%）、cylinder 114,612（13.4%）、capsule 57,344（6.7%）**；合计 856,864 个实体。
- 重力（全量 `glob` 扫描）：**94,400 集是 `(0,0,-9.81)`，134 集是 `(0,0,-19.62)`（仅 counterfactual gravity 变体）；`use_gravity` 全为 1**。没有零重力、没有倾斜重力、没有低重力。
- 阻尼：**全量 `static[:, :, 3:5]` 最大为 0**；`mujoco_backend.build_xml` 从头到尾没有写 `damping`，`_body(damp=...)` 默认 `(0,0)` 且没有族传它 → 该两维在 v11 是“死通道”。
- action：
  - 有 action 的 12 个族（collision/stack/scatter/domino/table/billiards/bowling/gap/furniture/stairs/shelf/ledge；5 个无 action：freefall/ramp/pile/stress/avalanche）。
  - 所有 `_push(...)` 的 `direction` **都是 `(1,0,0)`**（`scenes.py:125,158,176,280,311,350,378,432,479,518,556,579`）→ 全语料只有 +x 推力，没有 y/z、没有扭矩、没有多体并发。
  - 力大小按 `mass*accel` 生成（同一 accel 施加到不同质量上），`magnitude` 是牛顿；时间窗是常数力（start/end，2–40 帧）。
  - 16 个 shard 抽样：仅 **0.12%** 的 `(t,n)` 帧有非零 action。`action[...,3:6]` 全 0。
- `manifest.json` 顶层 `backend: "blender"`、`physics.substeps: 10`、`ground_friction: 1.0` 与逐集 `meta_json`（`backend: "mujoco"`、`substeps: 8`、`contact_tol: 0.02`）**不一致**；做新数据时应顺手修正 provenance，否则后续评估会拿错物理参数。
- `contact` 不落盘；由几何标签代替：`contact_batch_shaped` 只认 4 种 primitive shape，**`parts`（如 furniture 的桌腿）不参与接触标签**（只用主 primitive 的 half/shape）。
- 同分布已到边际≈0（`NEXT_STAGE.md:52`：“加同分布数据 / 高密度数据 | 9.4 万集后边际≈0”）。因此本报告只讨论“**不同**”的数据，而不是接着堆 v11 同分布。

---

## 2. 外部来源核实结果

### 2.1 总表

> “body 级状态”= 是否含每实体 `pos/quat/lin/ang`（不只是关节角或扁平 obs）；“action”= 是否含可对齐到实体的外部动作；“contact”= 是否有 pair 级接触标注；“接入”= 转成 ENTIA 的难度（高/中/低）与成本。

| # | 来源（链接） | 类型 | 许可证（核实） | 规模 | body 级状态 | action | contact | 判定 / 接入 |
|---|---|---|---|---|---|---|---|---|
| 1 | [Silicon23/mujoco-kinematics-probing](https://huggingface.co/datasets/Silicon23/mujoco-kinematics-probing) ★○ | MuJoCo 轨迹（自由刚体、单球） | **CC-BY-4.0** | 354 MB；10,000 clips；5 场景×2,000；64 帧@16 fps | **有**（每 clip 1 个球：pos/quat/lin_vel/ang_vel） | 无 | 仅布尔 `contact`/`n_contacts`，不分 pair、无力 | **辅助/校准（B−）**；中，1–2 人日 converter |
| 2 | [farama-minari/mujoco](https://huggingface.co/datasets/farama-minari/mujoco) ★○ | MuJoCo 离线 RL（Gymnasium MuJoCo，D4RL→Minari 重制） | HF 无 license 标注；Minari/Gymnasium 代码 MIT → **数据许可需核实** | 24.26 GB；11 task × expert/medium/simple | 否（obs=qpos/qvel/派生；如 halfcheetah obs 17、ant obs 105） | 是（joint torque/ctrl） | 否 | D；需 replay，3–5 人日，**不推荐** |
| 3 | [farama-minari/D4RL](https://huggingface.co/datasets/farama-minari/D4RL) ★○ | D4RL 离线 RL（AntMaze/PointMaze/Adroit/Kitchen 等） | HF 无 license 标注 → 需核实 | 15.42 GB | 否 | 是 | 否 | D；不推荐 |
| 4 | [farama-minari/metaworld](https://huggingface.co/datasets/farama-minari/metaworld) ★○ | Meta-World 专家演示（Minari 格式） | HF 无 license 标注；Meta-World 代码 MIT → 数据需核实 | 477 MB；50 task× expert-v0（50 集×500 步） | 否（obs 39D，robot+object 混合） | 是（4D） | 否 | D；不推荐 |
| 5 | [robomimic/robomimic_datasets](https://huggingface.co/datasets/robomimic/robomimic_datasets) ★○ | 机器人演示（robosuite/MuJoCo；robomimic HDF5） | **MIT**（HF 卡） | 文件合计 6.82 GB（usedStorage 12.0 GB）；v1.5 26 文件 | 否（obs + 扁平 `states`；lift 例 `states (59,32)`） | 是（7D OSC） | 否 | D；3–5 人日，不推荐 |
| 6 | [amandlek/mimicgen_datasets](https://huggingface.co/datasets/amandlek/mimicgen_datasets) ★○ | 机器人演示（robosuite/MuJoCo；48k demos） | **CC-BY-4.0**（HF 数据卡）；代码 repo 为 NVIDIA License | 149.0 GB；12 类任务 | 否（`states` 45D 扁平；obs 含 84px RGB） | 是（7D） | 否 | D；不推荐 |
| 7 | [yifengzhu-hf/LIBERO-datasets](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) ○ | 机器人演示（robosuite/MuJoCo；130 任务） | HF 卡 `apache-2.0`，但[官方 LIBERO README](https://github.com/Lifelong-Robot-Learning/LIBERO) 写 **Code MIT / Datasets CC-BY-4.0** → **冲突，按 CC-BY-4.0 保守处理** | 100.4 GB；libero_90 66.7 GB 等 | 否（RGB + gripper/ee/joint states） | 是（OSC delta） | 否 | D；可作环境/资产，不推荐直接训 |
| 8 | [RoboCasa365](https://robocasa.ai) / [robocasa/robocasa](https://github.com/robocasa/robocasa) / [robocasa/robocasa-assets](https://huggingface.co/datasets/robocasa/robocasa-assets) ○ | 机器人厨房演示 + 资产 | **代码 MIT；Assets & Datasets CC-BY-4.0** | 365 任务、2,500+ 场景、3,200+ 物体、600+ h 人类 + 1,600+ h 机器人数据（README）；assets 9.89 GB | 否 | 是 | 否 | D（资产可做场景素材，C） |
| 9 | [conglu/vd4rl](https://huggingface.co/datasets/conglu/vd4rl) ★○ | 像素离线 RL（dm_control/MuJoCo 派生） | **MIT**（HF 卡） | 33.2 GB；main/distracting/multitask | 否（64px npz 只有 image/action/reward/flags；见下） | 是（6D） | 否 | D；不推荐 |
| 10 | [OpenDILabCommunity/rl_unplugged_dm_control_suite](https://huggingface.co/datasets/OpenDILabCommunity/rl_unplugged_dm_control_suite) ★○ | RL Unplugged DMC（MuJoCo） | **Apache-2.0**（HF 卡；原文 README 头同） | 9.96 GB；9 个 `.npy`（cartpole…humanoid_run） | 否（dict：s={position,velocity}/a/r/discount/s_） | 是 | 否 | D；不推荐 |
| 11 | [robfiras/loco-mujoco-datasets](https://huggingface.co/datasets/robfiras/loco-mujoco-datasets) ★○ | 人形/四足模仿学习动作数据 | **CC-BY-NC-ND-4.0** | 1.97 GB；708 `.npz`；40 Hz | 部分：`qpos (565,26)/qvel (565,25)`，`xpos/xquat/cvel` 为空 | **无 action** | 否 | **D（NC-ND 不能改作衍生 / 不能商用）** |
| 12 | [haosulab/ManiSkill_Demonstrations](https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations) ○ | 机器人演示（**SAPIEN/PhysX，非 MuJoCo**） | Apache-2.0 | 5.17 GB（demos 下 150 个文件、16 个任务 zip） | 否 | 是 | 否 | D（不是 MuJoCo） |
| 13 | [lerobot/metaworld_mt50](https://huggingface.co/datasets/lerobot/metaworld_mt50) ○ | Meta-World 的 LeRobot 版 | Apache-2.0 | 45.86 GB；2,500 集 / 204,806 帧 / 50 任务 @80 fps | 否（`observation.state` 4D + `environment_state` 等） | 是（4D） | 否 | D |
| 14 | [eloisezeng/playground-test-v5-demos](https://huggingface.co/datasets/eloisezeng/playground-test-v5-demos) ○ | MuJoCo Playground 社区演示（Go1 森林导航） | MIT | 2.78 GB；obs 75D / 3D velocity action | 否 | 是（速度指令） | 否 | D；社区单用户生成 |
| 15 | [johnsutor/MuJoCoPickAndPlace-v1](https://huggingface.co/datasets/johnsutor/MuJoCoPickAndPlace-v1) △ | 社区 SO-101 MuJoCo 小 demo（LeRobot） | Apache-2.0 | 42.2 MB；10 集 / 4,725 帧 / 1 任务 | 否（LeRobot 关节/ee 列） | 是 | 否 | D（规模太小、关节） |
| 16 | [yixuan1999/interactive-world-sim-mujoco-data](https://huggingface.co/datasets/yixuan1999/interactive-world-sim-mujoco-data) △ | 名称含 MuJoCo 的 10k HDF5 集 | **无 license / 无 card** | 120.3 GB；train 10,000 + val 100 | 未核实（未抽检；不建议） | 未核实 | 未核实 | 未核实、无许可 → **不上推荐** |
| 17 | [physinfer-bench（Zenodo）](https://zenodo.org/records/24644445) / [GitHub](https://github.com/nelurad/physinfer-bench) ○ | 物理属性辨识 bench（**主引擎 PyBullet；MuJoCo 只做跨引擎测试**） | **data CC-BY-4.0 / code MIT** | 86.4 MB；2,880 集；60 Hz pose；480 mesh 物体 | 仅 pose (pos+quat xyzw)，无 vel | 无（probe） | 无 | D（非 MuJoCo 主数据；单物体） |
| 18 | [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie) ○ | **模型资产（无轨迹）** | repo 默认 **Apache-2.0**；**每个模型子目录另有 LICENSE（BSD-3/Apache/MIT 等，逐一不同）** | 模型库（臂/人形/四足/手等） | — | — | — | C：可作新形状/场景资产；**不是数据** |
| 19 | [google-deepmind/mujoco_playground](https://github.com/google-deepmind/mujoco_playground) ○ | 机器人环境/任务/策略/部署 | Apache-2.0 | 环境套件；**README 未发现公开轨迹数据集入口** | — | — | — | C：环境；需自己 rollout |
| 20 | [google-deepmind/dm_control](https://github.com/google-deepmind/dm_control) ○ | 环境套件 | Apache-2.0 | — | — | — | — | C；派生数据见 V-D4RL / RL Unplugged |
| 21 | [Farama-Foundation/Metaworld](https://github.com/Farama-Foundation/Metaworld) ○ | 50 任务环境 + scripted policy | **MIT** | — | — | — | — | C；官方无轨迹集，可用脚本策略自己生成 |
| 22 | [ARISE-Initiative/robosuite](https://github.com/ARISE-Initiative/robosuite) ○ | 模块化仿真框架/基准 | **MIT** | — | — | — | — | C；robo 演示在 robomimic/MimicGen/RoboCasa |
| 23 | [haosulab/ManiSkill](https://github.com/haosulab/ManiSkill) ○ | 并行机器人仿真 | Apache-2.0 | — | — | — | — | **不是 MuJoCo（SAPIEN/PhysX）** → C/D |
| 24 | [carlosferrazza/humanoid-bench](https://github.com/carlosferrazza/humanoid-bench) ○ | 人形 27 任务环境（MuJoCo） | MIT | 15 操作 + 12 运动 | — | — | — | C；未见轨迹集 |
| 25 | [rail-berkeley/d4rl](https://github.com/rail-berkeley/d4rl) ○ | D4RL 代码（数据已迁 Minari） | Apache-2.0（代码） | — | — | — | — | D；入口 |
| 26 | [RoboNet 论文](https://arxiv.org/abs/1910.02506) △ | **真机视频**（非 MuJoCo） | 来源冲突（二手标 MIT / CC-BY-4.0） → 需核实 | ~15M 帧、7 种机器人、4 个 lab | 否（像素） | 无 | 否 | D；不推荐 |

### 2.2 详细核实

#### A. 唯一“自由刚体 MuJoCo 轨迹”候选：`Silicon23/mujoco-kinematics-probing`

- URL：<https://huggingface.co/datasets/Silicon23/mujoco-kinematics-probing>；README 原始文本：<https://huggingface.co/datasets/Silicon23/mujoco-kinematics-probing/raw/main/README.md>
- 许可证：**CC-BY-4.0**（dataset card `license: cc-by-4.0`）；用途是 V-JEPA 2 表征探测（*Do Video World Models Encode Kinematics?*，CSE 493S）。
- **实测规模**：10,000 clips，5 个场景各 2,000：`constant_velocity / free_fall / constant_acceleration / wall_collision / ground_bounce`。每个 clip 64 帧 @ **16 fps**、256×256、4 s；文件为 5 个 `.tar`（每个约 68–72 MB，总计 354 MB）+ `manifest.jsonl`（2.3 MB）+ 5 张 preview。
  - 实测下载 `ground_bounce.tar`（68,249,600 B，8,001 个成员），抽看 `clip_000000/{labels.npz,meta.json,clip.mp4}`；另外拉取全量 `manifest.jsonl`：**10,000/10,000 的 `n_objects=1`**；`has_collision=true` 只在 `wall_collision`、`ground_bounce`（各 2,000）。
- **字段（实测 labels.npz）**：`time (64,)`、`pos (1,64,3)`、`quat (1,64,4)` wxyz、`lin_vel (1,64,3)` world、`ang_vel (1,64,3)` **body frame（README 明确）**、`pix (1,64,2)`、`in_frame (1,64)`、`n_contacts (64,)`、`contact (64,)`（自上一帧以来是否发生任何接触）、`mass (1,)`、`size (1,)`（=球半径）、`momentum (64,3)`、`kinetic_energy (64,)`、`potential_energy (64,)`。
  - 实测 sample clip：`pos[0]=(0,0,10.67)`、`mass=1.5883`、`size=0.7927`、`contact.sum()=5`；`meta.json` 有 `objects[0] = {shape:"sphere", size, mass, restitution:0.6053, friction:0.7, rotationally_symmetric:true}`、`params = {gravity:[0,0,-19.75], gravity_magnitude, gravity_class:"ood_high", gravity_reversed:false, ...}`、`derived.restitution_measured=0.4767`、`init_state`、`scene`（floor/wall）。
  - 重力分布（README）：70% |g|∈[5,15]，15% [1,5)，15% (15,50]；`free_fall` 50% 翻转重力方向。**所有物体都是均匀球 → 姿态/角速度/转动惯量对 probe 不可见，四元数基本恒定**（实测 sample 中 quat 只有极小的 z 旋转）。
- **接入 ENTIA 的字段映射**（可行但只适合辅助）：
  | ENTIA | 来源 / 做法 |
  |---|---|
  | `pos/quat` | `labels.pos/quat` 直接可用（wxyz 一致） |
  | `linvel` | `labels.lin_vel` 直接（世界系） |
  | `angvel` | 源为 **body frame**；ENTIA 用 world frame（`mj_objectVelocity flg_local=0`）→ `ω_world = R(q) @ ω_body`，先在 1 个 clip 上数值验证 |
  | `static` | dynamic 球：mass=`labels.mass`、half=(size,size,size)、shape=sphere、friction=meta.objects[].friction、restitution=meta.params.restitution；再加 1 个 static floor entity（half 取大值），restitution 用 meta.scene.surface_restitution |
  | `action` | **无** → 全 0；action 条件分支无法训练 |
  | `glob` | gravity=`params.gravity/9.81`；`dt*60=60/16=3.75`；use_gravity=1；phase=t/64；n_frac=2/32 |
  | `contact` | 源只有 `contact` 布尔（any contact since previous frame）与 `n_contacts` 计数，无 pair/力；若要 pair 级需自己用几何标签在“球 vs floor/wall”上重算 |
  | length | 64 帧（v11 是 128）；需 pad + `time_mask`，或单独一个 64 帧的数据集 |
  - **工作量估计**：converter 1–2 人日（含角速度坐标系验证、contact 重算、64 帧 pad、normalizer）。**只建议用于‘重力方向/弹跳’的 held-out probe 或少量辅助 loss**，不建议混入主训练（单球、无 action、16 fps、128→64 帧会引入 OOD `dt` 语义）。若用它当主训练，OOD 风险远大于收益。
- 备注：README 的 `snapshot_download("IOAI-ISC/mujoco-kinematics-probing")` 里的 `IOAI-ISC` 组织当前 API 返回 401；能访问的是 `Silicon23/...`（同一份 354 MB）。

#### B. 关节机器人 / 控制任务轨迹（有轨迹、但不是 ENTIA 实体语义）

| 数据集 | 实测/文档字段 | 为什么不能直接用 |
|---|---|---|
| **farama-minari/mujoco**（24.26 GB，11 任务×expert/medium/simple） ★ | 我们的样本 `invertedpendulum/expert-v0/main_data.hdf5`：100 个 `episode_*`，每个 `actions (1000,1) float32`、`observations (1001,4) float64`、`rewards/terminations/truncations`。元数据：`halfcheetah/medium-v0` 1,000 集 1,000,000 步，obs 17、action 6、env=HalfCheetah-v5；`ant/medium-v0` 1,047 集 999,116 步，obs 105。 | obs 是 `qpos/qvel`/派生量拼接，**不是 body 级**；动作是关节力矩（action 6D/8D 等），不是实体外力；**没有 contact 标签**；一个主体通常是 1 个 articulated 模型。需要 replay 才能得到 per-body 量（且 action 对齐不成立）。 |
| **farama-minari/D4RL**（15.42 GB） ○ | 目录：antmaze、pointmaze、hammer/relocate/door/pen（Adroit）、kitchen、minigrid。经典 locomotion 的 D4RL 数据在 `farama-minari/mujoco`。 | 同上；而且镜像无 README/license 标注。 |
| **farama-minari/metaworld**（477 MB，50×expert-v0） ★ | `pick-place/expert-v0`：50 个 episode；`actions (500,4)`、`observations (501,39)`、`rewards/terminations/truncations`。Sawyer 关节机械臂 + 物体，obs 39D 混合。 | 关节机器人；obs 只有少量物体状态，无全 body；无 contact；数据来自 scripted expert。 |
| **robomimic**（6.82 GB 文件 / 12.0 GB storage） ★ | `v1.5/lift/ph/low_dim_v15.hdf5`：200 demos；demo_0 `actions (59,7)`、`obs/object (59,10)`、`obs/robot0_*`（eef/joint/gripper）、`states (59,32)`（MuJoCo 状态 flatten）、`rewards/dones`、`next_obs`。 | 关节 Panda + 物体。`states` 可以 replay 得到 per-body（需 env XML），但动作是 OSC 7D；**无 contact**。属于“重放转换”而非“读出来就能训”。 |
| **MimicGen**（149 GB，48k demos） ★ | `source/stack.hdf5`：10 demos；`obs` 含 `agentview_image (87,84,84,3)`、`object (87,23)`、robot 列；`actions (87,7)`、`states (87,45)`；robomimic HDF5 格式。 | 同上；且 149GB 体量、许可要同时看 NVIDIA License（代码） vs CC-BY-4.0（HF 数据卡）。 |
| **LIBERO**（100.4 GB，130 任务） ○ | 官方 HDF5：`obs/{agentview_rgb, eye_in_hand_rgb, gripper_states, ee_states, joint_states}` + `actions/rewards/dones`（robosuite 演示格式；本次未下 100GB 样本，仅 README/复现脚本核对）。 | 关节 Panda；大量 RGB；没有 body 级 pos/quat/vel 与 contact。许可在 HF 卡与官方 README 间冲突（apache-2.0 vs CC-BY-4.0）。 |
| **V-D4RL**（33.2 GB） ★ | `vd4rl/multitask/cheetah_run_random/64px/*.npz` 实测：`reward/is_first/is_last/is_terminal/image(501,64,64,3)/action(501,6)`。64px 无 proprio 状态；84px 为 hdf5（README）。 | 像素型 offline RL（dm_control，关节动物）；没有 `pos/quat/vel`/contact；动作 6D 关节控制。 |
| **RL Unplugged DMC（OpenDILab 镜像）**（9.96 GB，9 `.npy`） ★ | `cartpole_swingup.npy` 实测：`(40000,)` object 数组；每条 `{'s':{'position':(3,),'velocity':(2,)}, 'a':(1,), 'r', 'discount', 's_', 'a_'}`。其他文件：humanoid_run 4.72 GB，manipulator_insert_* 2.06 GB 等。 | DMC 的观测字典，不是 per-body；无接触；关节控制。 |
| **LocoMuJoCo**（1.97 GB，708 npz） ★ | `DefaultDatasets/mocap/UnitreeH1/highjump.npz` 实测：`qpos (565,26)`、`qvel (565,25)`、`frequency=40`、`joint_names`；`xpos/xquat/cvel` 是空数组；**无 action**。 | 许可 **CC-BY-NC-ND-4.0**（非商用 + 禁止衍生）→ 转换本身就是衍生；且是人形关节数据。 |
| **ManiSkill_Demonstrations**（5.17 GB） ○ | `demos/` 下 150 个文件、16 个任务 zip；HDF5/JSON。 | **SAPIEN/PhysX，不是 MuJoCo**；关节机器人。 |
| **lerobot/metaworld_mt50**（45.86 GB，2,500 集） ○ | LeRobot：`action` 4D、`observation.state` 4D、`environment_state`、`next.reward/success`；80 fps。 | 关节机器人（MetaWorld Sawyer）；没有全 body。 |
| **eloisezeng/playground-test-v5-demos**（2.78 GB） ○ | Go1 四足森林导航：75D obs / 3D velocity action；MIT；社区单用户生成；来源 repo `Jaeha0526/playground_test`。 | 单个体、关节四足、非 ENTIA 实体集。 |
| **johnsutor/MuJoCoPickAndPlace-v1**（42.2 MB） △ | LeRobot；10 集、4,725 帧、SO-101；Apache-2.0。 | 关节臂小 demo，数据量不足。 |

#### C. 模型 / 环境 / 资产库（**不是轨迹数据**）

- **MuJoCo Menagerie**（[repo](https://github.com/google-deepmind/mujoco_menagerie)）：README 第一句即 “a collection of high-quality models for the MuJoCo physics engine”。**只有模型（XML + meshes）**；顶层默认 Apache-2.0，但每个模型子目录的 `LICENSE` 不同（BSD-3-Clause / Apache-2.0 / MIT 等，README 表格逐项列出）。→ 可用于**新形状/新场景几何与视觉**，不是训练轨迹。
- **MuJoCo Playground**（[repo](https://github.com/google-deepmind/mujoco_playground)，Apache-2.0）：环境、RL 任务、硬件工作流；README 未发现公开轨迹数据集入口。要数据得自己用其策略 rollout；社区有 `eloisezeng/...` 的自采 Go1 demo。
- **dm_control**（[repo](https://github.com/google-deepmind/dm_control)，Apache-2.0）：环境；无内置轨迹数据；衍生：V-D4RL、RL Unplugged DMC。
- **Meta-World**（[repo](https://github.com/Farama-Foundation/Metaworld)，MIT）：50 任务环境；官方无轨迹集；可用 scripted expert 生成，已有 Minari/LeRobot 版本（上表）。
- **robosuite**（[repo](https://github.com/ARISE-Initiative/robosuite)，MIT）：框架；本身不带演示集。
- **ManiSkill 2/3**（[repo](https://github.com/haosulab/ManiSkill)，Apache-2.0）：**基于 SAPIEN（PhysX），不是 MuJoCo**；其 demonstrations 与 MuJoCo 无关。
- **HumanoidBench**（[repo](https://github.com/carlosferrazza/humanoid-bench)，MIT）：27 个 MuJoCo 人形任务；未见轨迹集（仓库含低层策略权重）。
- **Gymnasium**（MUJOCO 环境）：MIT；环境本身不是数据。

#### D. 相邻但不可用作 MuJoCo 主数据

- **PhysInfer-bench**（[Zenodo](https://zenodo.org/records/24644445)、[GitHub](https://github.com/nelurad/physinfer-bench)）：2,880 集、60 Hz、无噪 pose（pos+quat xyzw）、`mu`/`e` 真值、480 个 mesh 物体、四个泛化 split；**主引擎 PyBullet**，MuJoCo 只做 IID/novel-shape 的跨引擎测试；每场景 1 个物体；无 action、无 contact、无 vel；data CC-BY-4.0。→ 不可直接训；可参考它的“单物体+材料真值”评测设计。
- **RoboNet**（[arXiv](https://arxiv.org/abs/1910.02506)）：真实机器人视频/视频预测（约 15M 帧、7 机器人、4 lab）；不是 MuJoCo；许可证来源冲突，需核实。
- **V-D4RL / RL Unplugged / Physion++** 等图片或视觉 benchmark：不提供 ENTIA 所需实体级 13-D 状态。

---

## 3. 外部 → ENTIA 的转换可行性（若要用外部数据）

### 3.1 最优外部候选：`Silicon23/mujoco-kinematics-probing`（仅辅助）

- 转换步骤（预计 1–2 人日）
  1. `tar` 解包 → 读 `manifest.jsonl` 按 scenario 分组；抽 5 个 clip 做坐标系核对。
  2. 逐 clip 写 `ep_*.npz`：N=2（球 + floor / wall 的 static）；T=64（可选 pad 到 128，`mask` 后段 False）。`static` 的 15 维按 §2.2.A 填；floor/wall 用 static `etype=1`、`mass=0`、half 取足够大（floor 可令 `half=(7.5,7.5,0.05)`，但地面外推不参与训练）。
  3. 角速度：`ω_world = R(q) @ ω_body`；用首帧重力/接触做数值 sanity check（自由落体段应满足 `v(t+1)-v(t) ≈ g*dt`）。
  4. action 全 0；glob 按 §2.2.A；`contact` 用几何标签（球心到 floor 平面距离 ≤ r + 2cm）或把 `contact` 布尔放到 (ball,floor) 这一 pair。
  5. 单独保存为 `data/shards_silicon23_aux`，**不要**与 v11 混合重算 stats（dt、帧长、n_ent 不同）。
- 预期收益：**重力方向（含反向）、不同 |g|、bounce** 的独立 probe 基准（对齐 §4 的重力方向扩展）。**不建议**进主训练：单球、对称、无 action，不能提供接触/动作/多体监督。
- 如果一定要“外部扩展训练规模”：这条路没有快车道；只有把 D4RL/Minari 的 qpos/qvel + env XML 做 MuJoCo replay，重新推 per-body `xpos/xquat/qvel`、重算 contact、把关节 torque 映射成“按关节质量加外力”（近似且语义改变）——**不推荐**（3–5 人日/任务族，且会污染 action 语义）。

### 3.2 机器人演示（robomimic/MimicGen/LIBERO/RoboCasa/MetaWorld）为什么不能“直接转”

| 需要的东西 | 机器人数据里是什么 | 转换问题 |
|---|---|---|
| 每实体 `pos/quat/lin/ang` | 只有 obs（关节角/末端位姿/RGB）或扁平 `states`（qpos+qvel） | 需用原 env XML + MuJoCo replay 才能算出每 link 的 xpos/xquat；计算量大、需版本对齐 |
| 实体静态属性 | robosuite 默认的 mass/friction/inertia 在 XML 里，但 `states` 无 friction/restitution | 要 parsing XML；多数 contact 参数是默认值/不可辨识 |
| 6-D 外力 action | OSC delta pose（7D）/关节力矩；作用于“机械臂控制器” | **语义无法对应** ENTIA 的 `xfrc_applied[body,0:3]`；机械臂是 articulated，不能拆成自由刚体 |
| pair 级接触 | 无（force/torque 传感器有少数 site） | 只能几何重算，且机器人 link 的 mesh 接触 vs ENTIA 的 primitive 假设不一致 |
| 60 Hz / 128 帧 | 20–80 Hz、长/短 episode 不等 | 需重采样、窗口切分；action 与 dt 强耦合 |

→ 结论：这类数据**可做机器人策略/表征学习、可做资产来源**，不能作为 ENTIA 自由刚体世界模型的训练集。最合理的利用方式是“**只把它们当教材**”：借鉴任务设计（stack/billiards/bowling/table/stairs/shelf/furniture 已在 v11 中有对应的自由体版本），而不是把轨迹搬过来。

---

## 4. 本地 factory 的扩展性审查

### 4.1 哪些能改、哪些改起来贵

| 维度 | 现状（代码） | 改动量 | 说明 |
|---|---|---|---|
| 重力向量 / `use_gravity` | `_finish(gravity=..., use_gravity=...)`、`build_xml` 直接写 `<option gravity>`、`build_glob` 归一化 | **0（scene 级即可）** | **schema 1.1 已支持任意 3 维重力**；当前只有 -9.81 / -19.62 |
| 摩擦 / 恢复 / 质量 | `_body()` 已有 `friction/restitution/mass`；各 family 有自己的范围 | **0（改采样/权重）** | 没有全局统一分布；需新家族版本的配比记录 |
| 阻尼 `lin_damp/ang_damp` | static 有 2 维；`_body(damp=...)` 默认 0；`build_xml` **没有把 damping 写进 XML** | 小改（backend） | 需在 `build_xml` 的自由关节上写 `damping`（或 `model.dof_damping[dof:dof+6]`），并验证 | 
| 形状 | `schema.SHAPES` 4 种；`build_static` one-hot；`contact_label` 仅 4 种 | **大改 → schema 1.2** | 新增 `mesh/cone/` 等要改 `schema.py`（`STATIC_DIM`、`SHAPES`、`activate`、`assert`）、`contact_label`、`api.py`/`report.py` 的 `static_dim` 推断，且必须重训 |
| 复合部件 `parts` | `EntitySpec.parts` + `build_xml` 物理上支持（furniture 的桌腿） | 小改即可多用 | **但** `static` 只表示第一 primitive；`contact_label` 不看 parts → 接触标签有偏；只能做“视觉/物理上的复合”，语义弱 |
| 初始姿态 | `_body(quat=...)`、`quat_axis_angle` | 0 | 现成 |
| 支撑高度/台阶/货架 | `table/furniture/stairs/shelf/ledge` 已有；参数全随机 | 0–小 | 只需扩大参数范围/权重/新变体 |
| 物体数量（≤32） | `n_max=32`；`pile` 12–20、`stress` 20–28；实测 3–29 | 0–小 | 32 是上限；加 30–32 需改 family 采样 |
| action 方向/多体/时变 | 只有 +x 恒定力、单个 eid；`acts = {a.eid: a}` 是 dict → 同一 eid 多 action 会覆盖 | 小–中 | 不同 eid 多动作可行；同一 eid 多个时间窗/正弦力要改 backend（当前 1 个 ActionSpec/eid）；6D 扭矩需 backend 写 `xfrc[3:6]` + 模型语义（`action[..., :3]` 的 prior 仍只看 3 维） |
| 新 family | `BUILDERS` + `DEFAULT_WEIGHTS` 注册即可 | 0.5–2 人日/族 | 17 族里多数结构可复用（_body/_push/_finish） |
| 接触标签 | 几何 `contact_batch_shaped`，2 cm 容差；4 种 primitive；不看 parts | 0（已有）；新形状要改 | 不是 MuJoCo 真 contact manifold |
| 训练输入维度 | `world_model.in_dim = STATIC_DIM + 3 + 6 + 3 + 3 + ACTION_DIM`；`api.py`/`report.py` 用 `static_dim>=15→1.1` 推断 | 跟 schema 联动 | 任何 static 维变化都要改这 4 处并重训 |

### 4.2 扩展方向：成本 / 收益 / 风险 / 最小验证实验

> 成本是“工程+数据”的粗估（1 人日≈1 个熟悉本仓库的工程师 6–8 小时）；收益是相对当前 94,534 集后“同分布边际≈0”的**增量**；验证一律先做小规模 pilot，再用固定 bench + 新 OOD slice 判定（判据见 §5）。

| 优先级 | 方向 | 具体做法 | 成本 | 预期收益 | 风险 | 最小验证实验（建议规模） |
|---|---|---|---|---|---|---|
| P1 | **重力方向/大小/零重力** | `spec.gravity` 改成倾斜（如绕 y 轴 10–25°）、低重力（0.5×）、高重力（2×）、`use_gravity=False`/0；`counterfactual` 扩到低/高/倾斜 | 0.5–1 人日（只写采样包装/新变体） | **高**：当前 99.86% 是 -9.81z；`glob` 已编码 3 维重力，可直接学 `g` 的泛化 | 倾斜增加 bump/穿透（QA 87.5%）；零重力 dead_scene 严重（65.8%）；会改 `glob` 分布，旧 normalizer 需重算；qa 的“ground penetration/out_of_bounds”要重新阈值；analytic gravity prior 只在 `use_gravity` 生效 | **2,000 集**，5 族×400（collision/scatter/stack/ramp/freefall）；tilt 15°、half-g、zero-g 各若干；看 QA 接受率、h60（OOD-gravity slice）、旧 core bench 是否退化 |
| P1 | **材料分布**：摩擦/恢复/质量 | 分别做低/高两段（摩擦 ∈{0.02–0.1, 0.8–1.0}、恢复 ∈{0–0.05, 0.85–0.95}、mass 10^U(-1.0,1.1)），并做同场景“材料反事实对” | 0.5–1 人日 | **高**：v11 的摩擦 U(0,1)、恢复 U(0,0.6)、质量 ±0.6–0.9 dex；材料是 CF 任务核心 | 极端材料 QA 接受率 78.3%；可能放大速度/出界；<br>与旧分布统计混合后 `sigma` 变化 | **2,000 集**：friction-extreme / restitution-extreme / mass-wide 各~650；测 QA、材料反事实 slice、per-family h60 |
| P1 | **启用阻尼** | backend 给自由关节写 `lin_damp/ang_damp`（dof_damping 6 维：前 3 线性、后 3 角）；`_body` 采样 `DAMPING_VALUES={0,0.1,0.5}`；重新生成 | 0.5–1 人日（改 `build_xml`/`_run`） | 中–高：目前阻尼是“死通道”（全 0），可让模型第一次学衰减；补 material 维度 | 需要改生产代码 + 现有 checkpoint 需重训；`dof_damping` 作用方式（每 dof 的 6 维 vs 每 body）需确认；旧数据 damp 全 0 → 混合训练可能被旧分布拉回 0 | **200 集** A/B：同 seed damp=0 / lin=0.1 / ang=0.5，量 `v(t)` 衰减 & QA；确认 `damping` 真生效后再扩到 2,000 |
| P1 | **action 分布** | 方向改为球面均匀（当前**全部 +x**）；多体并发（不同 eid 各一个 ActionSpec 可）；短冲量/长推动；拓宽 accel 范围；可选：改 backend 支持同一 eid 多段/时变 | 1–2 人日 | **高**：当前 action 只在 0.12% 帧非零、全是 +x；模型容易忽略 action（历史已见 `action_prior` 失败）；多样性是最缺的监督 | 多体并发 QA 79.2%、3D 方向 84.2%；可能让“action 条件”难学；同一 eid 多 action 目前被 dict 覆盖（需改 backend）；力矩 action 超出当前 3 维语义 | **2,000 集**：3D 方向 1,000 + 多体 600 + 冲量/变幅 400；同场景 5 档力 scale 的 action 敏感性（Δpos(2.5× vs 0.3×)）；看 OOD action slice |
| P2 | **支撑/地形变化** | 把 `table/furniture/ledge/shelf/stairs` 参数范围拉大（桌高 0.3–1.2、台阶数 3–10、货架层数 2–5），并把这些族权重从 9.5% 提到 ~15%；新增“窄台/双台/斜台+台阶”变体 | 1–2 人日 | 中–高：v11 上“静态支撑上的运动”占 29.9% 实体-步、58.2% 的 h120 误差（`NEXT_STAGE.md:64`）；这些族样本最少（ledge 518、stairs 728、shelf 744、furniture 1593） | ledge 当前 QA 接受率只有 75%；支撑几何多，初始 overlap/穿透率高；部分族 `parts` 的 contact 标签有偏 | **2,000 集**：table/ledge/shelf/stairs/furniture 各 400，抬高/窄台/多层；测各 support 族 h60 与 QA 拒绝率 |
| P2 | **物体数量/密度** | `pile` 扩到 24–32 体；混合形状的 pile；`stress` 拆分 train/eval；n_ent 上限 32 的覆盖 | 0.5–1 人日 | 中：v11 n_ent 均值 9.06，pile 误差占 h120 的 58.3%；真正 28–32 体覆盖极少 | 初始 overlap 导致 QA 拒绝（stress 16/20、pile 18/20）；contact 矩阵 O(N²)、显存/时间变大 | **1,000 集**：24–32 体混合形状 pile 500 + stress-like 500；看接受率、显存/step 时间、N 泛化 |
| P2 | **新 family（primitive 内）** | 例：`tilted_plane`（斜板+低摩擦+多球）、`funnel`（静态 V 形板收拢）、`conveyor`（kinematic 传送带）*、`domino_circle`、`projectile_range`（抛物线+多目标）、`brick_wall`（多层砖墙倒塌）、`newton_cradle`（球链） | 0.5–2 人日/族 | 中–高：**同分布边际≈0，唯一的新信息来自新结构**；还能扩充 contact/旋转/链式碰撞 | 新 family 的初始布局/稳定性要调；可能引入不可能学或太难的样本；权重需限制避免盖过旧分布；* kinematic 还涉及 etype 语义（模型有 static mask，kinematic 未被训练过） | 每族 **500–1,000 集**先看：QA 接受率、接触覆盖、是否“死场景”；过则以 4–5k 扩；建议 4–6 族组合成 12–20k |
| P3 | **新形状（schema 1.2）** | 例：cone（用 mesh 近似）、mesh（凸包/多凸分解）、空心杯/桶（复合 parts 或 mesh）、薄板/多米诺变体 | **3–7 人日 + 重训** | 中（long-term）：形状多样性是“不同”的根，但会破坏 1.1 兼容 | 改 `STATIC_DIM`/`SHAPES`/`activate`/`assert`/`contact_label`/`api`/`report`/`world_model`；contact label 需新几何；mesh 碰撞/惯量复杂；旧 94,534 集需 pad/迁移；必须从头或重训 | **暂缓**。只做 1 个新形状 × 1 family × 500 集，确认 contact 标签与 QA 可行，且要单独 1.2 checkpoint 对照；**不要**在 P1 未验证前做 |
| P3 | **外部资产做场景** | Menagerie 模型/ RoboCasa 资产（CC-BY-4.0/各异）转 mesh/碰撞；用于装饰或静态障碍 | 1–2 人日（每类） | 低–中：视觉/几何多样性；对 13-D 状态学习帮助有限 | 许可逐资产不同；mesh→碰撞代理、惯量、接触标签都要重算；属于 schema 1.2 的前置 | 暂缓；先用 primitive 验证 |

**优先级判断**：P1 的 4 项几乎都在**现有 schema 1.1** 内、不需要改模型维度，且直接补 v11 最明显的“死通道/集中分布”；P2 是结构多样性；P3 是重投资。**先做 P1，不要先改形状。**

> 备注：“斜面/多米诺/胶囊/台阶/货架/家具”并非全新：`ramp`、`avalanche`、`domino`、`capsule`、`stairs`、`shelf`、`furniture` 已在 v11 中。真正缺的是**参数范围、数量和配比**，以及 cup/bucket 这类真正空心/曲面形状（需 schema 1.2）。

### 4.3 实测可行性（不耗显存的小探针，已停）

在**未改生产代码**的前提下，用 `_scratch/data_sources_probe/probe_variation.py` 对 6 个族×20 个新 seed 做了 7 组 spec 级变体（共 840 次 rollout，用 `MujocoBackend`+`qa.check`，**只用 CPU、未训练**）。结果（`variation_probe.json`）：

| 变体 | QA 接受 | 平均 vmax | 平均位移 | 观察 |
|---|---:|---:|---:|---|
| baseline | 107/120 = 89.2% | 3.21 | 1.82 m | 现有 QA 下 baseline 也有 ~11% 拒绝 |
| gravity 倾斜 15° | 105/120 = 87.5% | 4.30 | 3.81 m | **可跑**；穿透/出界略增 → 需要新阈值/重采 |
| gravity 0.5× | 110/120 = 91.7% | 2.70 | 1.94 m | 可跑（死场景更多） |
| zero-g (`use_gravity=False`) | 79/120 = 65.8% | 1.65 | 2.23 m | **dead_scene 39** → 必须只用于有 action/初速度的族，并调 QA |
| action 方向 3D 随机 | 101/120 = 84.2% | 5.94 | 6.26 m | 可跑；位移大，需收 accel 上限 |
| 两体并发 action | 95/120 = 79.2% | 5.24 | 5.56 m | 可跑；穿透增加 |
| 材料极端（μ 0.02/0.98、e 0.02/0.92、mass 10^[-1,1.1]） | 94/120 = 78.3% | 4.76 | 4.14 m | 可跑；dead/出界多 → 需要过采样+阈值 |

→ 结论：**重力、材料、action 方向/多体都可在现有 spec/backend 下直接实现**，无需 schema 变更；但 QA 接受率在 65.8%–91.7% 之间波动，**必须按轴预留 10–35% 的 over-generation**，并在 QA 里对新轴加条件。以上为探索性证据，不是训练收益证据。

另外做了 **17 族 ×20 个新 seed（9910 开头）** 的接受率复测：**329/360 = 91.4%**，360 次 rollout 共 48.0 s（单进程，含 QA，≈0.133 s/集）。分族最低：collision 13/20、ledge 15/20、freefall/stress/avalanche 16/20、counterfactual 17/20；多数为 20/20。拒绝原因以 `ground_penetration / dead_scene / initial_overlap / out_of_bounds` 为主。

---

## 5. 排序建议

### a) 最优外部可下载数据与转换路线

- **没有“可直接转主训练”的外部数据**（这是本次调研的核心结论；依据见 §2、§3）。
- **最优外部可下载候选（辅助）**：`Silicon23/mujoco-kinematics-probing`（CC-BY-4.0，354 MB）
  - 用途：重力方向（含 reversed）、|g| 扫描、bounce 的独立探针 / 辅助评测；**不作为主训练集**。
  - 做法见 §3.1；工作量 1–2 人日；只落盘 `data/shards_silicon23_aux`，单独 stats，不混 v11。
- 次选（不推荐，仅当必须“外部 + 动作”时）：D4RL/Minari 的 MuJoCo 任务 → 用 Minari env + qpos/qvel replay 生成 per-body 状态 → 重算 contact；**动作语义无法对齐**，且成本 3–5 人日/族，需接受“丢弃 action 语义”或“近似映射”。**不要把它当默认路线。**
- 机器人操作数据（robomimic / MimicGen / LIBERO / RoboCasa / MetaWorld / LocoMuJoCo / V-D4RL / RL Unplugged DMC / ManiSkill）：**不选择**（§2.2.B、§3.2）。

### b) 最实际的本地生成方案（推荐）

**分两阶段，先 pilot 再扩量；全程不动 v11 与网络维度。**

#### 阶段 0：准备（0.5–1 天）
- 新建 `data/raw_v12`、`data/shards_v12`，**不覆盖** `data/shards_v11`。
- 新 seed 区间：**200,000,000 起**（v11 实际使用 15,055,810–88,001,799，且 `(family,seed)` 全部唯一；新段与之无交集）。不重用 v11 的任何 seed。
- 生成时顺手修两个 provenance：`manifest.json` 顶层 `backend: "mujoco"`、`physics = {fps:60, substeps:8, iterations:20, contact_tol:0.02}`（当前是旧值，见 §1.2）；新 manifest 记为 `variant`/`axis`。
- 建议先把 §4.2 的 P1 四个轴各实现为一个轻量 wrapper（`scenes.py` 内或新 `variation.py`，由 `--axis` 选择），**不要改旧 family 的默认行为**（保持 v11 可复现）。

#### 阶段 1：Pilot —— **12,000 集 accepted**（申请约 15,000）
- seed 范围：**200,000,000–200,014,999**（15,000 个连续 seed；按轴分层分配，避免 `generate.py` 单一加权采样把某个轴淹没；推荐用新脚本按“轴→族→seed”显式排班）。
- 目标构成（accepted，共 12,000）：
  | 轴 | 集数 | 内容 |
  |---|---:|---|
  | 重力 | 2,000 | 倾斜 15°±5°（1,000）、0.5×g（400）、zero-g（300，只用 action 族）、2×g（300） |
  | 材料 | 2,000 | 低/高摩擦、低/高恢复、宽质量；其中 500 做同场景材料反事实对 |
  | 动作 | 2,500 | 3D 方向 1,200；多体并发 600；冲量/变幅/加长窗 700 |
  | 支撑 | 2,000 | table/ledge/shelf/stairs/furniture 各 400，参数范围拉大、权重临时提高 |
  | 数量/密度 | 1,500 | `pile` 24–32 体、混合形状；另 500 个 stress-like（建议只做 eval 切片） |
  | 新 family | 2,000 | 先 2 个 primitive 新族（如 `tilted_plane`、`brick_wall`）×1,000；也可 4 个 ×500 |
  | （合计） | **12,000** | 如需加阻尼（需 back-end 改动），从材料中分 1,000 并在 pilot 前单独验证 |
- **QA**：
  - 运行 `vwmodel.factory.qa.check`（阈值沿用：`max_speed 60`、`max_penetration 0.15`、`min_alive_speed 0.30`、`min_alive_disp 0.02`、`min_mask_frac 0.95`），并记录 `rejects`。
  - 新轴单独 gate：gravity 轴要求 `|g|`、`use_gravity` 字段与 spec 一致；zero-g 不得计入 dead_scene 拒绝（改成“有非零 action 且位移>阈值”）；action 轴要求非零 action 帧占比（按轴统计）与 QA 接受率 ≥ 目标。
  - 按 §4.3 实测预留 over-generation：17 族×20 seed 的总体接受率 91.4%（360 次；6 族 baseline 探针为 89.2%），tilt 87.5%、3D action 84.2%、multi action 79.2%、material extreme 78.3%、zero-g 65.8% → 统一**申请 15,000，按轴分配**（zero-g 单独 1.5×）；目标：**整批 accepted ≥ 12,000 且每轴 ≥ 其目标的 90%**。
  - 去重/泄漏：`(family, seed)` 唯一；新族 seed 段独立；`ShardDataset` 的 `crc32("family:seed")` split 会自动把新 episode 分入 train/val（`data/dataset.py:36–52`），所以**不要手工改 seed 或 family 名**；新族名用新字符串即可。
  - 新增字段检查：`n_ent ≤ 32`；`pos/quat/linvel/angvel` 无 NaN；`quat` 归一化；重力字段值在 `glob` 中对；与 v11 的 `static` 语义（shape one-hot、type one-hot）一致。
- **时长 / 算力**：
  - 单集 128 帧 @60 fps = **2.13 s** 仿真；12,000 集 ≈ **7.1 小时**仿真时间（只是数据的内容时长，不是墙钟）。
  - 墙钟（本机实测单进程）：0.09–0.14 s/集（含 QA）；按 0.133 s × 15,000 请求 ≈ **33 分钟单进程**。若 `generate.py` 的线程池 4–8 真正并行为线性可到 ~5–10 分钟；**本次未验证并行加速**；建议在**不跑并行训练**的时段跑、workers ≤4。生成期间会吃 CPU/内存，**不要与训练并行**。
- **磁盘**：
  - 实测每集：raw **96.5 KB**、shard **161.3 KB**（另 manifest ≈0.31 KB/集）。
  - 15,000 请求 ≈ raw 1.45 GB + shard 2.42 GB ≈ **3.9 GB**（accepted 12k ≈ raw 1.16 + shard 1.94 ≈ **3.1 GB**）。
  - 当前盘空闲约 **191.6 GB**（调研开始时）。
  - 换算：每 10,000 集 ≈ raw 0.97 GB + shard 1.61 GB ≈ **2.58 GB**；50,000 集 ≈ **12.9 GB**；100,000 集 ≈ **25.8 GB**。
- **打包**：`python -c "from vwmodel.data.shards import pack; pack('data/raw_v12','data/shards_v12', shard_size=512)"`（`pack` 自 2026-12-20 无 CLI，需 Python 调用）。打包后核对 `n_episodes`、`schema_version=1.1`、`manifest.backend/physics`、`stats.json`。**不要**直接把 v12 合并进 v11 的 manifest；先在独立目录评测，再决定是否并库。

#### 阶段 2：扩量到 **50,000 集 accepted**（pilot 过 Go 后）
- seed 范围：**200,000,000–200,065,000**（65,000 个申请，~91% 接受 → 约 59k 可用，取 50k）；或沿用 pilot 的轴配比等比放大（P1 轴各 8,000–10,000，新族 8,000–10,000，其余类似）。若 pilot 表明某轴无收益，砍掉该轴、把量转给有信号的轴。
- 50,000 集：raw ≈ 4.83 GB + shard ≈ 8.07 GB ≈ **12.9 GB**；单进程 0.133 s × ~55,000 ≈ **2.0 小时**；8 线程若线性 ~15–20 分钟（未验证）。
- **Go/No-Go 判据**（沿用 `NEXT_STAGE.md` 的口径，勿改口径）：
  - 主指标：新 OOD slice 上 h60 相对同起点 control **≥5%**，且 72 场景配对 bootstrap 95% CI 不跨 0；
  - 旧核心 72 场景 h60 退化 **<3–5%**（且 h6 退化 <10%，per-family 不退化 >10%）；
  - 分族：至少 1 个目标族 h60 改善 ≥10%，且 collision/scatter/stack 不退化 >10%；
  - 噪声标准：h60 逐场景 sd≈7.68 cm、SE≈0.9；**不看单次总均值**，用配对 CI；<0.5 cm 的 h60 变化不叫提升（`NEXT_STAGE.md:74`）。
  - 通过才做 50k 扩量；不通过就缩小到有效轴（多数情况下 12k pilot 已足够判断）。

#### 阶段 3：可选（仅在 P1/P2 都证明有用后）
- 4–6 个新 primitive 族（4–6k/族 → 20–30k 集）与 30–32 体 pile；
- schema 1.2：新形状（cone/mesh/杯桶）——需要单独分支 + 重训，预计 3–7 人日 + 全量重训；不在本轮。

### c) 不推荐的方向

1. **直接下载 D4RL/LIBERO/MimicGen/RoboCasa 等 15–150 GB 机器人数据来训 ENTIA**：语义（关节/控制器/接触）不匹配，转 replay 成本高，且许可/版本/资产繁杂；投入产出比差。
2. **用 V-D4RL / RL Unplugged DMC / RoboNet**：没有 body 级状态/接触；V-D4RL 的 64px npz 实测甚至没有 proprio 状态。
3. **LocoMuJoCo**：CC-BY-NC-ND-4.0（禁商用 + 禁衍生）而转换即衍生；无 action；人形关节；**不碰**。
4. **把 Menagerie / ManiSkill / dm_control / Meta-World / robosuite 当“数据集”**：它们是模型/环境/资产；能拿到的只是“自己 rollout 的原料”。
5. **先改 schema 1.2 加 mesh/新形状**：在 P1 无 pilot 证据前不做；先吃 schema 1.1 内的免费多样性。
6. **再产一批“同分布 v11”**：`NEXT_STAGE.md:52` 已表明 9.4 万集后同分布边际≈0；应做上面“不同”的轴，否则只是复制成本。
7. **用未经核实的社区 HF 集**（`yixuan1999/...` 无 license；`johnsutor/...` 量太小）：不进训练、不做主来源。

---

## 6. 下一步可执行清单（按顺序）

> 本轮只读报告；以下为后续执行清单。命令在仓库根、`.venv\Scripts\python.exe` 下运行，**先确认当前没有并行训练/占内存任务**。

1. **封版 v11、建目录**（不动旧数据）
   - `New-Item -ItemType Directory data/raw_v12, data/shards_v12`
   - 记录：`data/shards_v11` 的 185 个 shard 不移动、不重打包；新数据只写 v12。
2. **实现 P1 变体（需改 `vwmodel/factory` 时单开分支/PR，不改旧默认）**
   - 重力：在生成入口对 `SceneSpec.gravity` 做 4 种采样；`use_gravity=False` 仅用于有 action 的族；
   - 材料：friction/restitution/mass 分段采样，并让 500 集以内做同场景反事实对（同一 base seed：参考 vs 变体；`pair_id`/`variant` 字段已有，沿用约定）；
   - 动作：`_push` 的 `direction` 取球面/半球随机，增加“不同 eid 并发”帮助函数（**注意 backend 用 `acts = {a.eid: a}`，同一 eid 不能给 2 个 ActionSpec，必须改 dict → list 才支持时变**）；保持 `magnitude = mass*accel` 的既有物理设计，另加“固定 force 跨质量”对照组；
   - 支撑：临时提高 table/ledge/shelf/stairs/furniture 的权重/参数范围；
   - 阻尼：`build_xml` 自由关节加 damping（或 `model.dof_damping`），先 200 集 A/B 验证生效再纳入；
   - 新族：先在 `_scratch`/草稿里做 2 个（如 `tilted_plane`、`brick_wall`），验证 QA/contact 覆盖再合入。
3. **跑 pilot**（15,000 请求 → 12,000 accepted；seed 200,000,000–200,014,999）
   - 建议新写 `_scratch/gen_v12_pilot.py`：按轴/族/seed 显式表 + `MujocoBackend.rollout` + `qa.check` + 原始 npz 命名（`ep_{family}_{seed:08d}.npz`，不要和 v11 重名）。
   - 记录每轴 `n_requested / n_accepted / rejects / 分族`；预计 33 分钟单进程（实测 ≈0.133 s/集）。
   - 对照验收：**accepted ≥ 12,000；各轴≥目标 90%；QA 原因可解释；无 NaN；`n_ent ≤ 32`；`(family,seed)` 全唯一且与 v11 无交集**。
4. **打包 + 统计**：`pack('data/raw_v12','data/shards_v12', shard_size=512, n_max=32)`；检查 `schema_version=1.1`、manifest 顶层 `backend=mujoco`（修掉旧残留）、`physics.substeps=8`、`stats.json`；磁盘/哈希；**独立**存放。
5. **评测（不得改口径）**
   - 先跑旧冻结 72 场景与 102 集独立审计集（`core_bench`/`bench_fast`，`--root data/shards_v11` 不动，仅替换/叠加新验证 slice）；
   - 新建“新轴 OOD slice”（每轴 50–100 集，仅来自 pilot 新数据且未参与训练），用同一冻结窗口、配对 bootstrap；
   - 从 `runs/loop/best_v11/ckpt_final.pt` 或当前最强 checkpoint 微调小步数（改动最小：加数据不换架构），测 h6/h24/h60/h120 与 per-family；记录配对 CI。
   - 判据见 §5.b 的 Go/No-Go。
6. **通过后**：扩到 50k（seed 200,000,000–200,065,000），重复 3–4；把 `data/shards_v12` 与新 manifest 纳入训练配方（在 config 里显式声明，不改 v11）；把新轴的 OOD slice 固化进审计集；写 `EXPERIMENT_LOG`。
7. **可选后续**：4–6 个新 primitive 族 + 30–32 体 pile → 再评估；schema 1.2 新形状单独立项（先改 `schema.py` 的 `STATIC_DIM/SHAPES/activate`、`contact_label`、`api.py`/`report.py` 的 dim 推断、`world_model.in_dim`，再重训）。

---

## 7. 未决 / 需核实（不要当作已定论）

- `farama-minari/*` 三个 HF 数据集的**数据许可**未在卡上标注（Minari/Gymnasium 代码 MIT 不等同于数据许可）→ 如需使用，先向上游/作者确认。
- LIBERO 数据许可：HF 卡（apache-2.0）vs 官方 README（datasets CC-BY-4.0）**冲突**；按更严格的 CC-BY-4.0 处理，仍需确认。
- MimicGen：HF 数据卡 CC-BY-4.0 vs repo NVIDIA License；机器人数据本身非本轮候选。
- RoboNet 许可来源冲突（MIT vs CC-BY-4.0）；未采信。
- `yixuan1999/interactive-world-sim-mujoco-data`（120GB、无 license、无 README）：未抽检格式，**没有**任何采用建议；需要时先看 1 个 12 MB 的 HDF5 + 解决许可。
- `Silicon23`：README 里的 `IOAI-ISC/...` 组织不可访问（401），可访问的是 `Silicon23/...`；生成代码"project repository"未给出链接 → 若要做正式转换，建议先向作者确认代码与 `ang_vel` 坐标系、`contact` 定义。
- `MuJoCo Playground` 是否后续会发布官方轨迹集：截至 2026-12-20 README 未见；如以后发布，值得重看。
- `farama-minari/mujoco` 的 `ant` obs 105（可能含接触力）等具体观测构成，本次未逐公式验证；不影响“非 per-body”结论。
- 本次**未做任何训练实验**；§4.3 的 QA/接受率只是 spec 级可行性，**不是**训练收益证据。

---

## 附录 A：本次实际下载与核验的产物（均在 `_scratch/data_sources_probe/`）

- `probe_hf.py`：HF API + README 元数据抓取（只取 JSON/README）。
- `hf_*.json`（18 个）：候选数据集的 HF 元数据（含 `siblings` 大小、license、cardData）；否则用 GitHub raw 的 LICENSE/README 与 Zenodo 页面核对。
- `readme_*.md`、`raw_repos/*`：README/LICENSE（GitHub raw 抓取；未用 GitHub API 超配额的部分以 raw 文件核对）。
- 小样本（总计约 136 MB）：
  - `ground_bounce.tar`（68.25 MB）→ 抽 `sample_labels.npz`, `sample_meta.json`, 以及 `clip_000000/clip.mp4` 未另行保留；
  - `samples/minari_mujoco_invertedpendulum_expert.hdf5`（6.16 MB）
  - `samples/minari_metaworld_pickplace_expert.hdf5`（9.54 MB）
  - `samples/robomimic_lift_ph_lowdim.hdf5`（21.08 MB）
  - `samples/mimicgen_source_stack.hdf5`（11.75 MB）
  - `samples/loco_mujoco_H1_highjump.npz`（0.12 MB）
  - `samples/rl_unplugged_cartpole_swingup.npy`（18.80 MB）
  - `samples/vd4rl_cheetah_run_random_64px.npz`（0.45 MB）
  - `kinematics_manifest.jsonl`（10,000 条，2.3 MB）、`kinematics_dataset_config.json`
- `probe_variation.py` + `variation_probe.json`：7 变体 × 6 族 × 20 seed 的只读 spec 级可行性探针（840 次 rollout）。
- `hf_probe_summary.json`：HF 元数据汇总。
- 依赖：`_scratch/pydeps/`（仅 h5py，用于读上述 HDF5 样本；不影响 `vwmodel`）。

> 本次没有下载或使用任何 ≥200 MB 的文件；未写 `vwmodel/`；未训练；未修改 `data/`。

## 附录 B：关键 URL 直链

- Silicon23 数据集：<https://huggingface.co/datasets/Silicon23/mujoco-kinematics-probing>
- Farama Minari MuJoCo：<https://huggingface.co/datasets/farama-minari/mujoco>
- Farama Minari D4RL：<https://huggingface.co/datasets/farama-minari/D4RL>
- Farama Minari Meta-World：<https://huggingface.co/datasets/farama-minari/metaworld>
- robomimic 数据：<https://huggingface.co/datasets/robomimic/robomimic_datasets>
- MimicGen 数据：<https://huggingface.co/datasets/amandlek/mimicgen_datasets>
- LIBERO 数据：<https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets>；代码：<https://github.com/Lifelong-Robot-Learning/LIBERO>
- V-D4RL：<https://huggingface.co/datasets/conglu/vd4rl>
- RL Unplugged DMC 镜像：<https://huggingface.co/datasets/OpenDILabCommunity/rl_unplugged_dm_control_suite>
- LocoMuJoCo 数据：<https://huggingface.co/datasets/robfiras/loco-mujoco-datasets>
- ManiSkill demos：<https://huggingface.co/datasets/haosulab/ManiSkill_Demonstrations>
- RoboCasa assets：<https://huggingface.co/datasets/robocasa/robocasa-assets>
- MuJoCo Menagerie：<https://github.com/google-deepmind/mujoco_menagerie>
- MuJoCo Playground：<https://github.com/google-deepmind/mujoco_playground>
- dm_control：<https://github.com/google-deepmind/dm_control>
- Meta-World：<https://github.com/Farama-Foundation/Metaworld>
- robosuite：<https://github.com/ARISE-Initiative/robosuite>
- ManiSkill：<https://github.com/haosulab/ManiSkill>
- HumanoidBench：<https://github.com/carlosferrazza/humanoid-bench>
- PhysInfer-bench：<https://zenodo.org/records/24644445> / <https://github.com/nelurad/physinfer-bench>
- D4RL：<https://github.com/rail-berkeley/d4rl>
- RoboNet 论文：<https://arxiv.org/abs/1910.02506>
