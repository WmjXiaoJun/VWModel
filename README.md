# ENTIA — 实体向量世界模型

> Entity-native simulation: 把场景拆成一堆物件，逐件推演它下一秒会去哪。

代码包名仍是 vwmodel。

**状态看板 / 前端演示**：打开 `demo/index.html`（内置 `demo/demo_data.js`，无需联网）。
包含当前最佳成绩、Model Zoo、class 路由交互、4 个 heldout class 场景的 GT vs base/specialist 回放。
也可以 `python -m http.server 8000 --directory demo` 后访问 `http://127.0.0.1:8000/`。

**GitHub Release v0.2.0（当前，research preview）**：[github.com/WmjXiaoJun/VWModel/releases/tag/v0.2.0](https://github.com/WmjXiaoJun/VWModel/releases/tag/v0.2.0) ·
上一版 v0.1.0：[releases/tag/v0.1.0](https://github.com/WmjXiaoJun/VWModel/releases/tag/v0.1.0) ·
`hf_release/` 是 Hugging Face 发布目录（Apache-2.0）。

**Hugging Face 模型**：https://huggingface.co/xiaojun666/entia-3s2 （public，Apache-2.0）

**当前最佳（2026-12-21）：ENTIA-3s2-soup**（`runs/loop/best_v13/ckpt_final.pt`，stride=2）
· 四个近 best checkpoint 等权平均：best_v12 + p5_acted4_stageB + post_v11_h30_s1 + post_v11_h30_p0_s1
· frozen h60 **9.814** vs 9.881（**−0.67%**，CI [−1.08,−0.27]%，54 胜 18 负）；h120 early h60 10.573 / h120 22.820
· audit102 h60 13.327 / h120 29.953；15/15 hard contracts PASS；v12 heldout 16.653、class heldout 10.752
· 这是小幅真实改进（<1%），h24/v12/class 基本持平或略差；上一版 best_v12 保留。

**上一版最佳：ENTIA-3s2**（`runs/loop/best_v12/ckpt_final.pt`，2026-12-19，stride=2）
· 4 种形状（box / sphere / cylinder / capsule）· schema v1.1 · 9.4 万集语料
· 15 个场景族（含家具 / 台阶 / 货架 / 悬空平台）· 1.69 M 参数
· **每次前向推进 2 个物理帧（1/30 s）；30 次调用 = 1 秒**，`world.stride == 2`

旧基线 **ENTIA-3**（`runs/loop/best_v11/ckpt_final.pt`，stride=1，每次 1 帧）保留作为对照。
两个模型都在同一批冻结 72 场景、3 个窗口、**同一偶数物理帧网格**（2,4,…,h）上评分：

| 口径 | ENTIA-3 基线 | ENTIA-3s2 新最佳 | 变化（配对 bootstrap 95% CI） |
|---|---|---|---|
| 冻结基准 horizon=120 early：h6 / h24 / h60 / h120 | .321 / 2.633 / 11.330 / 24.524 | .345 / 2.481 / **10.636** / **22.968** | h60 **−6.1%** [−9.6, −2.4]；h120 **−6.3%** [−10.0, −2.6] |
| 冻结基准 horizon=60 全窗口：h6 / h24 / h60 | .682 / 3.481 / 10.793 | .675 / 3.249 / **9.881** | h60 **−8.5%** [−10.3, −6.6]，67 胜 5 负 |
| 独立审计集（17 族×6 集，排除冻结 72；同偶数帧）h60 / h120 | 14.152 / 32.099 | **13.453** / **30.304** | h60 **−4.9%** [−9.3, −0.7]；h120 −5.6% |
| 硬契约（无泄漏/等变/mask/静态锁定/确定性/基准复现） | 15/15 PASS | 14/14 PASS（同检查，无审计） | — |

> 约束：h6（前 2–6 帧）在新最佳上变差约 7%（.321→.345），h24 与 h60 改善；碰撞/scatter 在
> 部分口径变差约 4–7%。**这是有统计显著性的净改善，不是每个族都变好，也不是通用物理引擎。**
> 旧 ENTIA-3 的冻结全帧 h60 是 11.114 cm（matched even-grid 为 11.330）；不要混用两种口径。
> 详见 [runs/VERIFICATION_STRIDE2.md](runs/VERIFICATION_STRIDE2.md)、`runs/loop/best_v12/score.json`。

> ⚠️ **旧版 7/7 验收表已作废**：其中 h60=3.6 cm 等数字来自 stride=4 验收；当时
> `ShardDataset.sample()` 的 stride 默认 bug 使采样/评测实际按 stride=1 跑、却按 4 倍物理帧计数
> （gate 的 h60 只到约 15 帧），因此不能作为模型正确性证据。历史记录保留在
> [RESULTS.md](RESULTS.md) 仅供考古。2026-12-18 的完整诊断/失败试验见
> [NEXT_STAGE.md](NEXT_STAGE.md)、[runs/DIAGNOSIS_metrics.md](runs/DIAGNOSIS_metrics.md)、
> [runs/ARCHITECTURE_REVIEW.md](runs/ARCHITECTURE_REVIEW.md)、[runs/EXPERIMENT_LOG_2026-12-18.md](runs/EXPERIMENT_LOG_2026-12-18.md)。

> **“完全正确”不可证**：`tools/verify_model.py` 把正确性拆成硬契约（15/15 PASS）、冻结/审计集统计精度、
> 明确 OOD 边界。训练分布外的通用物理正确性不能保证；审计集误差显著高于冻结基准，说明冻结 72 集偏容易。
> **ENTIA 不是 JEPA**：它预测显式物理状态（pos/quat/vel + 接触），不是在表征空间做 EMA target 预测；
> 区别与可行的 JEPA 辅助正则见 [JEPA_VS_ENTIA.md](JEPA_VS_ENTIA.md)。
> **当前没有用 3DGS/图像训练**（只吃 MuJoCo 状态）；像素→3DGS→ENTIA 能做什么、缺什么见
> [3DGS_TO_ENTIA.md](3DGS_TO_ENTIA.md)。
> **YOLO 只是感知前端**：class+2D bbox 不能给出 3D 位姿/速度/质量/摩擦/接触，类别先验≠物理属性；
> 缺口、最小验证与接口见 [YOLO_TO_ENTIA.md](YOLO_TO_ENTIA.md)。
> **“更多不同的 MuJoCo 数据”**：暂无可直接转成 ENTIA 多体轨迹的公开数据集；最实际的是本地 factory
> 做新族+域随机化（重力/材料/action/支撑等），外部数据集只做窄项评测。调研与 pilot 计划见
> [runs/DATA_SOURCES_2026-12-20.md](runs/DATA_SOURCES_2026-12-20.md)。
> **P1 pilot 已生成**：`data/shards_v12`，9,804 集 / 14 轴（新 seed 200M 起，与 v11 零交集）；
> 详见 [runs/P1_PILOT_2026-12-20.md](runs/P1_PILOT_2026-12-20.md)。
> 物理参数 class 先验（篮球/足球/玻璃杯/桌子/地板）见 [runs/PHYSICS_PRIORS_2026-12-20.md](runs/PHYSICS_PRIORS_2026-12-20.md)
> 与 draft `configs/physics_priors.json`；公开图像/视频许可与可用性见
> [runs/VIDEO_DATA_2026-12-20.md](runs/VIDEO_DATA_2026-12-20.md)。
> **class pilot 已生成**：`data/shards_class_v1`，1,257 集（8 class × 9 surface × drop/slide；
> class/material 在 meta sidecar）见 [runs/CLASS_PILOT_2026-12-20.md](runs/CLASS_PILOT_2026-12-20.md)；
> 给 AI 视频生成用的提示词见 [runs/VIDEO_PROMPTS_2026-12-20.md](runs/VIDEO_PROMPTS_2026-12-20.md)。
> **class-specialist 有效果但非通用最佳**：`runs/class_stageB/ckpt_final.pt` 在真 heldout class
> h60 8.55 vs best_v12 10.71（−20.2%），但旧冻结 14.81 → 只做 class 专用/演示；
> 完整 heldout 纠正见 [runs/HELDOUT_AUDIT_2026-12-20.md](runs/HELDOUT_AUDIT_2026-12-20.md)。
> **可开关的 class LoRA**：`runs/class_lora_s1/`（base best_v12 冻结，rank16）heldout class
> 10.71→9.10（−15.0%），adapter off 即原 best_v12；v12 LoRA 无效。见
> [runs/LORA_2026-12-20.md](runs/LORA_2026-12-20.md)。
> **class 路由**：`vwmodel.api.RoutedWorldModel`（ball 用 base，其余 class 用 specialist）在
> heldout class 10.71→8.49（−20.8%），通用仍用 best_v12；见 [runs/ROUTING_2026-12-20.md](runs/ROUTING_2026-12-20.md)。
> **单模型联合版**：`runs/joint_class_v11_s2/ckpt_final.pt`（v11 + 20×class 联合微调）class heldout
> 10.71→9.10（−15.0%），通用 9.881→9.989（+1.1%）；若能接受这 1% 折中，可只用这一个 checkpoint。
> 见 [runs/JOINT_SINGLEMODEL_2026-12-20.md](runs/JOINT_SINGLEMODEL_2026-12-20.md)。

## 0. 直接用起来（模型 API）

    from vwmodel.api import WorldModel
    import numpy as np

    world = WorldModel.load("runs/loop/best_v12/ckpt_final.pt")   # stride=2, schema 自动切换
    scene = world.new_scene([
        dict(type="dynamic", shape="capsule", half=(0.08, 0.08, 0.2), mass=0.4,
             friction=0.6, restitution=0.2, pos=(0.0, 0.0, 0.5)),
        dict(type="static",  shape="box", half=(2.0, 2.0, 0.05), pos=(0.0, 0.0, -0.05)),
    ])
    acts = np.zeros((30, 2, 6), np.float32)
    acts[:, 0, 0] = 12.0                     # 对第 0 个实体持续施加 12 N 的 x 向力
    out = world.rollout(scene, actions=acts, steps=30)   # stride=2：30 步 = 60 帧 = 1 s
    pos = out["pos"][0]                      # [30, n, 3]

**当前最佳每次前向推进 2 个物理帧（1/30 s）**，`world.stride == 2`；旧 ENTIA-3 为 1 帧/次。

冒烟测试：`.venv\Scripts\python.exe -m vwmodel.api`

**精度边界（务必先看）**：在训练分布内（10–30 个物体、常见场景族），当前最佳的
冻结基准 h60=**10.64 cm**、h120=**22.97 cm**；独立审计集 h60=**13.45 cm**、h120=**30.30 cm**。
误差随时间超线性增长且带符号均值≈0，即**发散**而非系统偏差——单模型无法再靠调参消除。
模型依赖训练分布里的场景统计：**不是通用物理引擎**，OOD 不能保证（少数合成探针正常 ≠ OOD 正确）。

## 0.1 演示与看板

打开 **`out/showcase2/entia-demo.html`**（单文件，含 15 段视频与全部训练数据）：
概览 / 分支交互 / 场景演示 / 训练看板 / 方法与依据 五个标签页。
重新生成：`python examples/build_portal.py`

## 1. 环境

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install mujoco numpy tqdm pyyaml pytest imageio-ffmpeg pillow
    .\.venv\Scripts\python.exe -m pip install --index-url https://download.pytorch.org/whl/cu130 torch
    .\.venv\Scripts\python.exe -m pip install laya        # 可选：结构化抉择选择器

实测环境：Win11 / i9-12900KF / 64 GB / RTX 3080 Ti 12 GB / Blender 5.0.1 / torch 2.14.1+cu130。

## 2. 一键流水线

    set PYTHONPATH=%CD%

    # 1) 采集（MuJoCo 真值 + QA 门禁，线程 6 路）
    .\.venv\Scripts\python.exe -m vwmodel.factory.generate --n 2400 --workers 6 --out data/raw_big

    # 2) 打包（N=32 padding，写 manifest + 归一化统计）
    .\.venv\Scripts\python.exe -c "from vwmodel.data.shards import pack; pack('data/raw_big','data/shards_big')"

    # 3) 反事实配对（同初态、改单参数）
    .\.venv\Scripts\python.exe -m vwmodel.factory.generate_pairs --n 120 --out data/raw_pairs
    .\.venv\Scripts\python.exe -c "from vwmodel.data.shards import pack; pack('data/raw_pairs','data/shards_pairs',shard_size=256)"

    # 4) 训练 S1（单步）→ S2（多步滚动）→ S3（反事实）
    .\.venv\Scripts\python.exe -m vwmodel.train.engine --root data/shards_big --out runs/stage1 --steps 2500 --batch-size 32 --window 16 --save-every 250
    .\.venv\Scripts\python.exe -m vwmodel.train.stage2 --root data/shards_big --out runs/stage2 --init runs/stage1/ckpt_final.pt --steps 1200 --h-start 4 --h-end 20
    .\.venv\Scripts\python.exe -m vwmodel.train.stage3 --root-pairs data/shards_pairs --out runs/stage3 --init runs/stage2/ckpt_final.pt --steps 400

    # 5) 验收（对齐设计文档 9.2）
    .\.venv\Scripts\python.exe -m vwmodel.eval.gate --ckpt runs/stage2/ckpt_final.pt --out runs/gate.json

    # 6) 对照 demo（预测 vs 真值，Blender 渲染）
    .\.venv\Scripts\python.exe -m vwmodel.render.demo --ckpt runs/stage2/ckpt_final.pt --horizon 60 --out out/demo

## 3. 仓库结构

    vwmodel/schema.py                张量契约（静态14 / 动态13 / 全局7 / 动作6），唯一真源
    vwmodel/geom.py                  四元数/旋转（numpy）
    vwmodel/factory/spec.py          SceneSpec / EntitySpec / ActionSpec
    vwmodel/factory/scenes.py        7 个场景族（freefall/collision/stack/scatter/ramp/counterfactual/pile）+ stress
    vwmodel/factory/backends/        mujoco（真值）/ blender（可视化，实验性）
    vwmodel/factory/qa.py            QA 门禁（穿地/出界/死场景/初始穿插）
    vwmodel/factory/contact_label.py OBB SAT 接触标注（单帧 + 批量）
    vwmodel/factory/generate.py      并行采集（线程 + 子进程）
    vwmodel/factory/pairs.py         反事实配对构造
    vwmodel/data/shards.py           分片打包 + manifest + 统计
    vwmodel/data/dataset.py          窗口数据集（RAM 缓存，split=train/val/full）
    vwmodel/models/                  integrator / set_transformer / world_model
    vwmodel/train/                   engine(S1) / stage2(S2 滚动) / stage3(S3 反事实) / losses
    vwmodel/eval/                    metrics / rollout / counterfactual / gate
    vwmodel/render/                  make_comparison / replay(Blender) / demo
    vwmodel/plan/                    selector / laya_selector

## 4. 物理标定结论（实测）

| 项 | 结论 |
|---|---|
| 摩擦组合律 | MuJoCo 取 **max(f1,f2)** → 地面/斜坡摩擦一律设 0 |
| 恢复系数 | MuJoCo 软接触基本非弹性；改用**子步内显式法向冲量**（出射法向速度 = e × 入射） |
| 质量 | `density = mass/volume`，惯性精确 |
| 帧率 | 60 Hz 采样，物理 480 Hz（8 子步） |
| Blender 刚体 | 不暴露速度/接触/力，kinematic 推杆不可靠 → 只做回放 |

## 5. 已验证的事实

* 采集确定性：同 spec 两次跑，pos/quat/vel 逐字节相同（`tests/test_determinism.py`）
* QA 通过率：~82%（2400 → 1979 集），主要拒绝原因是瞬时穿地 > 0.15 m
* S1（单步，248 万实体帧）：**1 步 MPJPE 0.35 mm**（门槛 5 mm）、接触 F1 0.99、H=6 → 0.78 cm（门槛 2 cm）
* 反事实评测通路可用：Spearman 0.64（S1 未微调，门槛 0.8）
* Blender 回放：PNG 序列 → imageio-ffmpeg 编码 mp4，已验证出片

## 6. 已知限制

1. **恢复系数是引擎参数化的**，不是严格物理 e；跨引擎需重标定。
2. 接触标签是几何 SAT（2 cm 容差）；MuJoCo 后端同时保留真实接触矩阵。
3. 长程滚动（H=60）仍是弱项，靠 S2 课程 + scheduled sampling 改善。
4. 反事实配对数据量偏小（104 组），S3 后需扩充。
5. `ActionSpec.magnitude` 单位是牛顿（力后端）；Blender 后端语义不同，manifest 记 `action_mode`，**不可混训**。

## 9. 当前状态（ENTIA-3 固化版）

| 项 | 值 |
|---|---|
| 发布模型 | `runs/loop/best_v11/ckpt_final.pt` |
| 训练语料 | 94,534 集（15 个场景族，4 种形状） |
| 参数量 | 1.69 M |
| 单次前向 | 1 个 60 Hz 帧 |
| 冻结基准 | h6 0.28 cm / h60 11.4 cm / h120 26.4 cm |
| 验收 | 7 项中 6 项通过（N 泛化卡在门槛线上） |

已知短板与原因：

- **2 秒以上误差快速增长**：接触序列混沌敏感，误差是发散不是偏差（带符号均值约 0）
- **N 泛化 0.30**：20–28 体场景单步误差比 12–20 体高 30%，且加高密度数据无效
- **域外场景不可用**：手搓单物体自由落体会明显偏慢，模型依赖训练分布统计

评测可复现性（三轮修复后确立）：

1. 训练、验收、基准都按 **1 帧/次** 采样，不存在 stride 不一致
2. 训练-验证划分按 **(场景族, 种子) 哈希** 永久确定，语料增长不会挪动样本
3. 冻结基准的 72 个场景记在 `runs/core_bench_frozen.json`，时间窗由 episode 键播种

历史实验（含负结果）见 [RESULTS.md](RESULTS.md)。

## License

Apache-2.0。见 [LICENSE](LICENSE)（模型权重、代码与文档同许可）。
