# ENTIA — 实体向量世界模型

> Entity-native simulation: 把场景拆成一堆物件，逐件推演它下一秒会去哪。

代码包名仍是 vwmodel。

**当前发布版：ENTIA-3**（`runs/loop/best_v11/ckpt_final.pt`）
· 4 种形状（box / sphere / cylinder / capsule）· schema v1.1 · 9.4 万集语料
· 15 个场景族（含家具 / 台阶 / 货架 / 悬空平台）

| 指标 | 实测 | 门槛 |
|---|---|---|
| 单步 MPJPE | **0.94 mm** | < 5 |
| h6 | **0.17 cm** | < 2 |
| h60（1 秒） | **3.6 cm** | < 10 |
| 稳定视界 | **120 帧** | > 90 |
| 接触 F1 | **0.92** | > 0.85 |
| 反事实 ρ | **0.97** | > 0.80 |
| N 泛化（12–20 → 20–28 体） | 0.30（门槛 0.30，**卡线**） | < 0.30 |

冻结基准（72 个固定场景，跨轮可复现）：h6 **0.28 cm** · h60 **11.4 cm** · h120 **26.4 cm**。
详见 [RESULTS.md](RESULTS.md)。

> **2026-12-18 重新校准（先看这个）**：`core_bench` 曾用 Python `hash()` 随机窗口（跨进程会变），
> 现已固定为 72 个冻结 episode × 3 个等距窗口，且默认读取 `data/shards_v11`。同一份 ENTIA-3
> 权重在 horizon=120 early-window 口径下为 **h6 0.268 / h24 2.490 / h60 11.114 / h120 24.320 cm**
> （per-h 独立窗口的 h60 为 10.598 cm）。`runs/loop/best_v11` 与 `runs/ft_longhz` 是同一份权重。
> 本轮没有超过该基线；失败的损失试验、已修 bug、新几何特征与下一步 P1/P2 路线见
> [NEXT_STAGE.md](NEXT_STAGE.md)、[runs/DIAGNOSIS_metrics.md](runs/DIAGNOSIS_metrics.md)、
> [runs/ARCHITECTURE_REVIEW.md](runs/ARCHITECTURE_REVIEW.md)、
> [runs/EXPERIMENT_LOG_2026-12-18.md](runs/EXPERIMENT_LOG_2026-12-18.md)。

## 0. 直接用起来（模型 API）

    from vwmodel.api import WorldModel
    import numpy as np

    world = WorldModel.load("runs/loop/best_v11/ckpt_final.pt")   # schema 自动切换
    scene = world.new_scene([
        dict(type="dynamic", shape="capsule", half=(0.08, 0.08, 0.2), mass=0.4,
             friction=0.6, restitution=0.2, pos=(0.0, 0.0, 0.5)),
        dict(type="static",  shape="box", half=(2.0, 2.0, 0.05), pos=(0.0, 0.0, -0.05)),
    ])
    acts = np.zeros((60, 2, 6), np.float32)
    acts[:, 0, 0] = 12.0                     # 对第 0 个实体持续施加 12 N 的 x 向力
    out = world.rollout(scene, actions=acts, steps=60)   # 60 步 = 60 帧 = 1 s
    pos = out["pos"][0]                      # [60, n, 3]

**一次前向推进 1 个物理帧（1/60 s）**——不是 4 帧。

冒烟测试：`.venv\Scripts\python.exe -m vwmodel.api`

**精度边界（务必先看）**：在训练分布内（10–30 个物体、常见场景族），
1 秒误差约 **1–4 cm**，2 秒约 **26 cm**。误差随时间超线性增长且带符号均值≈0，
即**发散**而非系统偏差——单模型无法再靠调参消除。
手搓的、与训练分布差异很大的场景（例如只有一个物体自由落体）会明显偏慢：
模型依赖训练分布里的场景统计，**不是通用物理引擎**。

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
