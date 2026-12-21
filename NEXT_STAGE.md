# ENTIA 下一阶段路线（2026-12-18 重校准）

> 结论先行：**当前瓶颈不是模型容量，也不是“再加数据”，而是（1）长视界训练信号被损失截断/折扣，（2）模型没有任何显式的支撑/接触几何输入。**
> 先把评测基准与训练信号修可信，再用 P1 几何特征 / P2 stride 两条可证伪路线推进；
> 不预设指标会涨，每步都按冻结基准 + 逐场景配对 bootstrap 验收。

## 0. 当前可信基线（2026-12-19 更新）

**新最佳：ENTIA-3s2**（`runs/loop/best_v12/ckpt_final.pt`，stride=2，从 ENTIA-3 两阶段微调：
`stride2_s1` h4→16 调用 500 步 → `stride2_s2` h8→30 调用 400 步）。
与 ENTIA-3 在同一冻结 72 场景、3 窗口、**同一偶数物理帧网格**上评分：

| 口径 | ENTIA-3 | ENTIA-3s2 | 变化 |
|---|---:|---:|---:|
| horizon=120 early：h6 / h24 / h60 / h120 | .321 / 2.633 / 11.330 / 24.524 | .345 / 2.481 / **10.636** / **22.968** | h60 −6.1% [−9.6,−2.4]；h120 −6.3% [−10.0,−2.6] |
| horizon=60 全窗口：h6 / h24 / h60 | .682 / 3.481 / 10.793 | .675 / 3.249 / **9.881** | h60 **−8.5%** [−10.3,−6.6]，67 胜 5 负 |
| 独立审计（102 集，同偶数帧）h60 / h120 | 14.152 / 32.099 | **13.453** / **30.304** | h60 −4.9% [−9.3,−0.7]；h120 −5.6% |
| 硬契约 | 15/15 PASS | 14/14 PASS | — |

- **P2 通过 Go**（固定在物理帧口径；h60/h120 配对 CI 均不跨 0；审计集方向一致）；
  但 h6 在 early-window 口径退化 +7.5%，collision/scatter 部分口径退化 4–7%，不是每族都更好。
- 注意：`ENTIA-3` 的冻结**全帧** h60=11.114 与上面的**偶数帧** h60=11.330 不是同一口径；不要混比。
- 原始：`runs/loop/best_v12/score.json`、`runs/VERIFICATION_STRIDE2.md`、
  `runs/compare_stride2_s2_h60.json`、`runs/compare_stride2_s2_h120_h60.json`、`runs/compare_audit_stride2_h60.json`。

`runs/loop/best_v11/ckpt_final.pt`（= `runs/ft_longhz/ckpt_final.pt`，SHA-256 前缀 `667E2344C694478A`，1.69 M 参数）

| 口径 | h6 | h24 | h60 | h120 |
|---|---:|---:|---:|---:|
| 72 个冻结场景 × 3 窗口，horizon=120（early-window，可快速对比） | 0.268 cm | 2.490 cm | **11.114 cm** | **24.320 cm** |
| 每个 h 单独定窗口（per-h 3 窗口；h6 0.377 / h24 2.741 / h60 10.598 / h120 24.320） | 0.377 | 2.741 | **10.598** | **24.320** |

- **`best_v11` 与 `ft_longhz` 是同一份权重**。历史里的 12.483 与 11.354/11.114 是同一模型换了窗口口径，不是“长视界微调失败”。从此只引用同一协议、同一份结果文件。
- 旧 `core_bench.py` 用 Python `hash()` 播窗口种子（进程级加盐）→ 同一 checkpoint 跨进程可差 ~0.5 cm(h60) / ~0.8 cm(h120)。已修：CRC32/固定等距窗口；新增 `tools/bench_fast.py`（只读 72 条 episode，几秒出分数）与 `tools/compare_bench.py`（逐场景配对 bootstrap）。
- `data/shards_big` 已清空，生产语料是 `data/shards_v11`（94,534 集，schema 1.1）；`core_bench` 默认根已改为 `data/shards_v11`，`load_model`/`ShardDataset` 会按 checkpoint/manifest 自动激活 schema。

### 0.1 验证结果（2026-12-19）

- `python tools/verify_model.py`：硬契约 **15/15 PASS**（schema/参数、冻结集全在 val 且与 train 不重叠、静态体锁定、单位四元数、确定性、teacher-forcing 一致、masked padding 不泄漏、实体顺序等变、免费 rollout 不读未来状态、action 有效、切片读=真实 npz、metric 手算一致、基准逐集可复现）。
- **独立留出审计集**（val 中 17 族 × 6 集 = 102 集，排除冻结 72；同样 3 窗口）：h6 0.368 / h24 3.380 / **h60 13.883** / h120 31.82 cm；其中原 6 个核心族 h60 12.993，其他 11 族 h60 14.369。  
  **审计集明显难于冻结 72 集的 11.114 cm** → 冻结基准是特定子集，对外必须同时报审计数，不能把 11.114 当总体期望。
- OOD 探针只是边界说明（不是通过/失败门禁）；少数单物体自由落体探针表现正常也不证明 OOD 正确。
- **“完全正确”不可证**：这是一个学习到的近似模拟器。本报告可证明的是“硬契约 + 分布内统计误差 + 明确失效边界”；详见 `runs/VERIFICATION.md` 与 `runs/verification_report.json`。
- **ENTIA 不是 JEPA**：它是显式物理状态空间预测器 / neural simulator；JEPA 预测 latent target 表征。区别和可行的“JEPA 辅助正则”方案见 `JEPA_VS_ENTIA.md`。

## 1. 已证伪 / 暂不再投入

| 方向 | 结果 | 说明 |
|---|---|---|
| 加容量 | wide_s1（d=192,5层）h60 23.96；wide_s2 中断 h60 14.01 | 都未超过 11.11；容量不是当前主瓶颈 |
| 模型汤 / 预测集成 | 更差 / −0.8% | 旧记录 |
| 加同分布数据 / 高密度数据 | 9.4 万集后边际≈0；N 泛化 0.309→0.312 | 上限在模型/训练信号 |
| 硬解析力先验 / 接触阻尼 / 手写 contact_solver | 单体推动好但整体退化；solver 真实堆叠发散 | 保留为以后成对冲量学习的对照，不直接接回 |
| 直接替换成长视界 Huber+uniform+√h（本日实测） | `runs/lh_huber_v1` step100 h60 13.09/h120 31.08；`runs/lh_v2` step100 h60 14.12/h120 30.38 | 高 teacher-forcing 阶段 rot/lin/ang 项主导，早期精度被牺牲；不是最终结论，但**不能再只换一个 loss 跑 2000 步** |
| 权重共享迭代 | 零样本 30.35→69.30→97.02 cm | 不做，除非重训 |

**仍需读代码才能确认的两点**：11-15 之前 `--stride!=1` 的训练/验收因 `sample()` 默认 stride=1 失效，旧 stride4 loop 结果作废；本日已修 `sample(stride=None → self.stride)`，但 stride 实验尚未重跑。

## 2. 本日最重要的诊断证据

详见 [`runs/DIAGNOSIS_metrics.md`](runs/DIAGNOSIS_metrics.md) 与 [`runs/ARCHITECTURE_REVIEW.md`](runs/ARCHITECTURE_REVIEW.md)。

1. **长视界梯度几乎为 0**：旧 `dynamics_loss`（γ=.85、cap=16、σ_inc=0.011824）下，61–120 步只占 loss 值 0.065%、loss 层梯度 0.004%、6 集 BPTT 参数梯度范数的 **0.17%**；pos 从 h=29 起 >50% 元素饱和、61–120 带饱和 81.8%。
2. **误差集中在 pile 与“静态支撑上的运动”**：h120 位置误差质量 pile 占 58.3%（最差 5 个 episode 全是 pile，占 33.2%）；仅静态支撑接触的运动体占 29.9% 实体-步却占 58.2% 误差；body-body 接触仅 20.2%。z 方向只占平方误差 4.6%，不是穿地，而是水平滑移/滚动/分叉。
3. **模型没有 pair 几何**：token 只有自身状态；contact head 的 pair 特征只在最后算辅助 logit，不回灌 dv。这是“静态支撑上的运动”误差的直接结构缺口。
4. **评测/训练卫生问题**：counterfactual 的 ref/cf 抽不同随机窗口；rollout contact F1 只算最后 batch 的前 5 步；val loss 的 pos 尺度曾错 2.34 万倍且窗口不固定；stage2 存 EMA 却评估 online；输入特征未标准化；loss 分母含 static 实体。本日已修前四项中的主要部分（见 §5），其余列入 P5。

## 3. 下一阶段路线（按优先级）

### P0 — 评测与训练基座（已完成，后续所有实验的前提）

- 冻结基准：72 episode × 3 窗口（`--horizon 120` 为快速对比口径；正式报数按 per-h 分别 benchmark）。
- `tools/bench_fast.py` 已实现只读切片加载；`tools/compare_bench.py` 用 72 个 episode 均值做配对 bootstrap，报告均值差 95% CI 和 per-family。
- **验收噪声**：h60 的逐场景 sd≈7.68 cm、SE≈0.9；不看单次总均值，必须看配对 CI、per-family，且 h6/h24 退化 <10%。<0.5 cm(h60)/<0.8 cm(h120) 的变化不叫提升。
- 修过的评测 bug：hash 随机窗口、schema 自动切换、数据根、stride 默认覆盖、counterfactual 不同窗、contact F1 只算末 batch、evaluate 的 pos 尺度、增量写 history。
- 修了但还没加测试/验收的：rollout contact F1（已改全 batch 全步聚合）— 需按新口径重跑 gate 才能引用新数字。

### P1 — 支撑/接触几何特征（已实现；full 与 static-only 两轮 adapter 均未过 Go，暂停 additive 版本）

- 新文件 `vwmodel/models/pair_features.py`：29 维逐实体摘要
  - 静态支撑（14 维）：point-to-OBB 最近点 gap、支撑法线（局部系）、接触力臂、力臂×法线、摩擦、重力·法线、相对法向速度、软接触计数；
  - 动态邻居（15 维）：最近邻居 gap、法线、力臂/力矩、相对速度、质量比、软接触计数。
- `WorldModel(use_geom=True)`：`tok += gate * geom_nn(g)`，`geom_nn` 两个 Linear（约 21k 参数），**gate=1 + 最后一层零初始化 → 与 best_v11 数值等价热启动，且 adapter 从第 1 步就拿到梯度**。早期 gate=0 版本 100 步只爬到 -0.01，几何几乎没被用上，已淘汰。
- 训练入口：`--geom`、独立学习率 `--geom-lr`（默认 `3e-4`；backbone 仍用 `--lr`），`cfg.use_geom` 落盘，`load_model` 自动识别。
- 单元测试：`tests/test_pair_features.py`（地面/box gap≈0、法线 +z、力臂 -z；动态邻居 gap 0.3 m；mask/padding；零输出层等价 warm-start + 首步梯度）。
- **Go 判据**：相对同起点 control，h60 ≥5% 且 72 场景配对 95% CI 不跨 0；pile/ramp/freefall 至少一族 h60 −10%；h6 退化 <10%；per-family collision/scatter/stack 不退化 >10%。
- 若 P1a 成立 → P1b：PairBlock（static+dyn 边注意力/消息传递，约 +150–250k 参数），再考虑 P3 学习型成对冲量（含 static 支撑反力，gate=0，质量归一/Newton 3）。
- 本日实测记录：
  - `runs/lh_huber_v1`（旧 loss=Huber δ1、uniform+√h、h16→60、lr5e-5）step100：h60 13.089 / h120 31.083 → 退化。
  - `runs/lh_v2`（Huber δ4、uniform、α=.75、h60→120、lr2e-5）step100：h60 14.123 / h120 30.375 → 退化。
  - `runs/geom_v1`（同 LR 3e-5 给 backbone+geom，gate 100 步只到 -0.00055）step100：h60 15.419 / h120 38.013 → 训练配方退化，几何基本没激活。
  - `runs/geom_v2`：backbone lr 1.2e-5、geom lr 5e-4、h24→60、300 步的对照，结果见 `runs/EXPERIMENT_LOG_2026-12-18.md`。
  - `runs/geom_v3`（冻结 backbone，只训 21k 参数零输出 adapter）：step150 h60 **11.252**（+1.24%，配对 95% CI [−0.20, +0.49]）、h120 25.022（+2.9%，CI 含 0）。
    - 分族：freefall h60 −7.1%（h120 −4.3%）、ramp h60 −6.1%（h120 −10.4%）、pile −1.5%；但 collision +12.5%、scatter +10.1%、stack +25.3%。
    - 解读：静态支撑族的改善方向符合诊断，但 dynamic-contact/acted 族退化，整体无净收益、未过 Go；**不部署**。
  - `runs/geom_v3_static`（`--geom-static-only --freeze-backbone`，只保留 14 维静态支撑特征，220 步）：
    - step200 最佳：h6 0.265 / h24 2.419 / **h60 10.906**（−1.87%，配对 95% CI [−3.88, +0.17]%）/ h120 24.197（−0.5%，CI 含 0）；
    - 分族：freefall −9.1%、pile −2.6%；collision +1.6%、ramp +0.1%、scatter +1.1%、stack +15.7%；
    - step220 final：h60 10.989（−1.13%，CI 含 0）。
    - 解读：去掉动态邻居特征后整体退化基本消失，是最接近提升的配置；但未达“≥5% 且配对 CI 不跨 0”的 Go 判据。
      **P1a / P1a.1 均不部署、不上 P1b/P3；转 P2。**（原始：`runs/compare_geom3_static_200_h60.json`）

### P2 — stride 2 微调（已完成，PASS）

- 已修 `ShardDataset.sample` stride 默认；`core_bench` 与 `tools/bench_fast.py` 已支持 `--stride/--model-stride` 与 `--metric-stride`，按**固定物理帧**评分。
- 公平 A/B：基线 stride1 与候选 stride2 都在偶数帧 2,4,…,h 上算（`--metric-stride 2`）。
  匹配后的基线：**h6 .321 / h24 2.633 / h60 11.330 / h120 24.524 cm**（≠ 全帧 11.114；不能混比）。
- 零样本 stride2（stride1 权重直接喂 stride2）：h6 .709 / h24 6.953 / h60 **19.707** / h120 36.374 → 必须微调。
- 实际路线：`runs/stride2_s1`：`--stride 2 --h-start 4 --h-end 16 --steps 500 --lr 3e-5 --gamma .98 --p-start .9 --p-end .15` →
  `runs/stride2_s2`：`--init stride2_s1/ckpt_final.pt --h-start 8 --h-end 30 --steps 400 --lr 2e-5 --p-start .85 --p-end .15`。
- Go：固定物理帧 h60 改善 ≥8–10%、h24 退化 <5%；No-go：<3%。
- **结果**：两阶段后固定物理帧 h60 9.881（−8.5%，CI [−10.3,−6.6]）、h24 3.249（−6.7%）、
  h6 .675（−1.0%）；horizon=120 early h60 10.636（−6.1%）、h120 22.968（−6.3%）；
  独立审计 h60 13.453（−4.9%，CI [−9.3,−0.7]）。**P2 PASS，`best_v12`。**
  注意 h6 在 early-window +7.5%，collision/scatter 也有 +4–7% 的个别族回退。

### P3 — 学习型成对冲量（前提：P1 有信号）

- 对每对 (i,j)（含 static 支撑）预测法向/切向冲量，按 `Δv_i += J_ij/m_i`、`Δv_j −= J_ij/m_j`；gate=0 初始化；不做手写几何 PGS。
- 预期 pile/ramp h60 −10–20%，动量残差 −≥30%；无信号就停。

### P5 — 输入/损失归一化等卫生项（与 P1/P2 单变量做）

- 输入白化：pos/σ_pos、lin/σ_lin、ang/σ_ang；static half 用米/log；action `asinh(F/20)` 或 F/m·dt 通道；补 `--action-scale` CLI。
- loss 的 valid 分母只算 dynamic；`entity_weight` 归一；stage2 加 support-gap/penetration；`clip_floor` 推理消融。
- 这些是 1–5% 级收益，不能与 P1 同时改导致无法归因。

## 4. 明确不做

- 不再用旧 `core_longhz.json` 的 12.5 与 `bench_v2` 的 11.1 比；不把不同 horizon 的 h6/h24/h60 混用。
- 不重做 capacity / soup / ensemble / 加同分布数据 / contact 权重提升 / 硬 action prior / 手写 solver / 纯权重共享迭代。
- 不做任何 stride 未修的 stride 实验；不用 teacher-forced val loss 选模；不只看总均值而忽略 pile / per-family。
- P1a 无 ≥5% 信号时，不上 P1b/P3。

## 5. 已落地代码/文档清单

| 文件 | 改动 |
|---|---|
| `vwmodel/eval/core_bench.py` | 稳定窗口、默认 `data/shards_v11`、3 窗口、per-family、per_episode、schema 自动 |
| `vwmodel/eval/report.py` | 按 checkpoint 权重自动激活 schema 1.0/1.1 |
| `vwmodel/data/dataset.py` | manifest 自动激活 schema；`sample(start=..., stride=None→self.stride)` |
| `vwmodel/train/losses.py` | 新增 `loss_mode=huber`、`horizon_mode=uniform`、`horizon_scale=sqrt/power`、`horizon_alpha`；旧默认完全保留 |
| `vwmodel/train/engine.py`, `stage2.py` | 透传新 loss 参数；每步写 history；支持 `--geom/--geom-lr`；cfg 记录 `use_geom` |
| `vwmodel/models/pair_features.py`, `world_model.py` | 29 维支撑/接触几何 + 零输出层等价热启动（gate=1）；GEOM 参数独立 LR；`--freeze-backbone` 消融 |
| `vwmodel/eval/counterfactual.py` | ref/cf 固定 `start=0` 同窗 |
| `vwmodel/eval/rollout.py` | contact F1 聚合所有 batch 的每一步（旧代码只算最后一个 batch 的前 5 步） |
| `tools/bench_fast.py`, `tools/compare_bench.py` | 只读 72 episode 的快速基准；配对 bootstrap 差值 CI |
| `tests/test_losses.py`, `tests/test_pair_features.py` | 损失非饱和/梯度/尺度 + 几何 ground sanity + 零输出层等价 warm-start 与首步梯度 |
| `tools/verify_model.py`, `tests/test_bench_stride.py` | 硬契约/审计/OOD 验证套件；stride 采样与物理帧指标单测 |
| `JEPA_VS_ENTIA.md`, `runs/VERIFICATION.md`, `runs/VERIFICATION_STRIDE2.md` | JEPA 概念对齐；ENTIA-3 与 stride-2 候选的验证报告 |

## 6. 复现命令（PowerShell，工作目录为项目根）

```powershell
$env:PYTHONPATH = (Get-Location).Path

# 快速冻结基准（几秒；输出含 per_episode）
.\.venv\Scripts\python.exe tools\bench_fast.py runs/loop/best_v11/ckpt_final.pt --out runs/bench_fast_base.json

# 两 checkpoint 配对 bootstrap（同 72 场景 × 同 3 窗口）
.\.venv\Scripts\python.exe tools\compare_bench.py runs/bench_fast_base.json runs/bench_fast_candidate.json --metric h60_cm

# 完整 core_bench（会加载全量 shards，慢；3 窗口 = [0,4,7] 对 horizon=120）
.\.venv\Scripts\python.exe -m vwmodel.eval.core_bench runs/loop/best_v11/ckpt_final.pt --root data/shards_v11 --windows 3 --out runs/core_bench_v2.json

# 新长视界损失示例（从 best_v11 微调；本日小步试验会退化，不要把此命令当已验证方案）
.\.venv\Scripts\python.exe -m vwmodel.train.stage2 --root data/shards_v11 --out runs/lh_try --init runs/loop/best_v11/ckpt_final.pt --steps 300 --batch-size 8 --h-start 60 --h-end 120 --lr 2e-5 --gamma 1.0 --p-start 0.7 --p-end 0.0 --loss-mode huber --horizon-mode uniform --horizon-scale power --horizon-alpha 0.75 --huber-delta 4.0 --log-every 20 --save-every 100

# 几何特征微调示例（独立 adapter LR）
.\.venv\Scripts\python.exe -m vwmodel.train.stage2 --root data/shards_v11 --out runs/geom_try --init runs/loop/best_v11/ckpt_final.pt --steps 300 --batch-size 16 --h-start 24 --h-end 60 --lr 1.2e-5 --geom-lr 5e-4 --gamma 0.98 --p-start 0.8 --p-end 0.1 --geom --log-every 20 --save-every 50

# stride-2 公平对比（两侧都在偶数物理帧上评分；h60 单独窗口）
.\.venv\Scripts\python.exe tools\bench_fast.py runs/loop/best_v11/ckpt_final.pt --horizon 60 --model-stride 1 --metric-stride 2 --out runs/bench_fast_base_grid2_h60.json
.\.venv\Scripts\python.exe tools\bench_fast.py runs/loop/best_v12/ckpt_final.pt --horizon 60 --model-stride 2 --metric-stride 2 --out runs/bench_fast_stride2_s2_h60_final.json
.\.venv\Scripts\python.exe tools\compare_bench.py runs/bench_fast_base_grid2_h60.json runs/bench_fast_stride2_s2_h60_final.json --metric h60_cm

# 可复现验证（当前最佳是 stride=2）
.\.venv\Scripts\python.exe tools\verify_model.py --ckpt runs/loop/best_v12/ckpt_final.pt --stride 2 --metric-stride 2 --baseline runs/bench_fast_stride2_s2_h120_final.json --no-audit --json runs/verification_stride2_report.json --md runs/VERIFICATION_STRIDE2.md

.\.venv\Scripts\python.exe -m pytest -q
```

## 7. 下一步顺序（P2 通过、P5 三轮后）

**P5 第一轮结论（详见 `runs/EXPERIMENT_LOG_2026-12-19.md §6`）**：
- `dynamic-only loss`：相对 matched control≈0（10.163 vs10.138）→ 不做。
- `clip_floor` 推理：h60 +14.8%、h120 +6.8% → 不做。
- `acted-weight 4`：优于 control（h60 −1.05%，CI [−1.63,−0.45]%；h120 early h60 −1.80%），
  但仍差于 `best_v12`（h60 +1.53%）→ 不替换。
- 关键控制结论：**从 `best_v12` 以 lr2e-5 再续训 300 步本身 h60 就漂 +2.6%**，所以后续 P5 必须更小 LR / early-stop，且必须带同配置 control。
  **`best_v12` 仍是当前最佳，不动。**
- **P5 第二轮（低 LR 5e-6、150 步）**：control h60 10.120（仍 +2.42%）、acted4 10.065（相对 control −0.54%，
  但相对 best +1.87%）；h120 early h60 11.111 vs 10.636。**acted4 仍未超过 best_v12，不采用。**
  结论：acted4 的相对收益可复现（−1.05% / −0.54%），但“从 best 续训必漂”未解决。
  **以后验证新损失必须从 stageA（`runs/stride2_s1/ckpt_final.pt`）跑完整 stageB，而不是在已收敛 best 上续训。**
- **P5 第三轮**：① fold 输入白化 = Adam 下的参数重参数化 no-op（val 曲线与 baseline 逐 step 相同，已停止）；
  ② acted4 从 stageA 完整 stageB：h60 9.865 vs 9.881（−0.16%，CI 含 0）、h120 early 10.687 vs10.636（+0.47%）→ 统计等价，**不替换**。
  **P5 全部候选均未超过 best_v12。**

**下一批（按优先级）**：
1. **数据 P1 pilot 已生成（2026-12-20）**：`data/shards_v12`，11,450 请求→**9,804 accepted**（14 轴，seed 200M 起，
   与 v11 零交集；详见 `runs/P1_PILOT_2026-12-20.md`）。下一步把它与 v11 混合训练，先看新轴 OOD 切片
   （`runs/bench_fast_v12_ood_slices.json` 当前 best_v12 切片基线 h60=18.24 cm；gravity_double 42.47、tilt15 35.76、
    low_friction 27.19）是否下降、旧冻结/审计是否不退化。外部数据只做辅助：没有可直接转 ENTIA 多体轨迹的公开 MuJoCo 数据集。
   ↳ 这是未按 heldout 过滤的探针；真正 heldout (168 集) best_v12=16.643（见 `HELDOUT_AUDIT_2026-12-20.md`）。
   **MIX1 已试（NO-GO）**：v11+3×v12+4×class 从 stageA 重跑 stageB，冻结 h60 +2.41%、v12 OOD +6.6%、
   class OOD −5.0%；不替换 best。详见 `runs/MIX1_2026-12-20.md`。下一配方需改（stage1 混入、低 LR 课程、adapter/分域头），不能只硬塞采样权重。
2. **非仿射表示/输入正则**：LayerNorm/非线性 action/asinh/新初始化，从 stageA 完整 stageB 对照；fold 白化已证明无效。
3. **support-gap / penetration 训练项**：静态支撑上的运动仍是主要误差源；需要单独做 support-gap 正则并验证 ramp/table 不退化。
4. **stride 4 或 stride2 更长视界**：必须在 matched even-frame + 审计集 + per-h 上重复验证；注意 h6 / collision / scatter 回退。
5. **可选 JEPA-style 辅助表示损失**：仅作为显式状态主损失的附加项（EMA target + stop-grad、防坍缩），先小权重；不做纯 latent 替代。
6. **验收口径**：`tools/verify_model.py` + `tools/bench_fast.py` + `tools/compare_bench.py`；旧 gate/7-7 数字已作废，不再引用。

## 8. 感知与数据路线（2026-12-20）

### 8.1 YOLO → ENTIA（详见 `YOLO_TO_ENTIA.md`）

- **YOLO 只解决“看见什么、2D 落在哪里”**（class + bbox + conf，可选 mask/2D OBB）；不输出 ENTIA 所需
  的 3D pos/quat/half/linvel/angvel、mass/friction/restitution/damping、contact、action。
- 当前 ENTIA **没有 class 字段**（static 里只有 shape one-hot），语料无图像/相机；要给 class 需要扩 schema（新字段/学习 embedding）并重训。
- 现实前端：检测 → 分割/跟踪 → 深度或多视图/3DGS → 3D 位姿/尺寸/速度 → class 先验 + 交互物理辨识 → 几何接触 → 拼回 36-D 输入。
- 只读扰动探针（初始帧，非 YOLO 实验）：1 cm pos 误差使 h60 10.64→10.97、h6 0.345→1.39；0.1 m/s 速度误差使 h60→12.14；
  mass×2 在 scatter 上 11.38→13.68、stack 3.24→4.15。**视觉状态误差会直接吃掉 h60 余量**；
  class 先验可缩小搜索范围，不能当“解决物理属性”。
- 最小验证：MuJoCo 渲染→小 YOLO→mask+depth 拟合 3D→跟踪速度→替换初态跑 ENTIA 消融；
  Go：pos RMS≲1cm、vel RMS≲0.05m/s、△h60≤1cm 且≤10%。

### 8.2 更多不同的 MuJoCo 数据（详见 `runs/DATA_SOURCES_2026-12-20.md`）

- 核实 D4RL/Minari、Meta-World、robomimic、MimicGen、LIBERO、RoboCasa、V-D4RL、RL Unplugged、LocoMuJoCo 等：
  都是关节机器人/控制数据，缺 per-body pos/quat/vel、材料 static、实体 action 和 contact，**不能直接转主训练**。
- 唯一外部自由刚体候选 `Silicon23/mujoco-kinematics-probing`（CC-BY-4.0，354MB，10k×1 球，16fps，无 action）只适合重力/弹跳辅助评测。
- 本地 factory 缺口实测：99.86% 重力是 -9.81z；**damping 全 0（build_xml 没写）**；action 仅 ~0.12% 帧非零且**全 +x**；
  静态支撑族仅 9.5%；box 62%。→ 先做 **P1 域随机化 pilot**：12,000 accepted（申请 15,000，seed 200,000,000 起；~33min，~3.9GB），
  重力方向/大小/零重力、材料、3D/多体 action、支撑参数、数量；过 Go 再扩 50,000。新数据放 `data/shards_v12`，**不覆盖 v11、不改维度**。
- 同步修 provenance：manifest 顶层 backend 写死 `blender`、physics 旧值；新 manifest 应写 `mujoco`/substeps=8/...
- **已执行**：`tools/gen_p1_pilot.py` + `vwmodel/factory/variation.py`（不修改旧 family），
  8 进程 216 s 生成 9,804 集；全量扫描无 NaN/Inf、quat 归一、seed/(family,seed) 与 v11 零交集；
  action 非零帧 0.12%→**0.56%**、非 -9.81z 重力 0.14%→**22.9%**；damping 仍为 0（待修）。
  另修了 `.gitignore`（`/data/` 只忽略根 data；此前 `vwmodel/data/` 源码包被误忽略、GitHub 缺文件）。

### 8.3 class→物理参数先验（详见 `runs/PHYSICS_PRIORS_2026-12-20.md`，draft `configs/physics_priors.json`）

- 可行的是**带不确定度的 class 模板**，不是“一类一个真值”：FIBA 篮球 750–770mm/580–620g、1.8m 回弹→e≈0.76–0.78；
  IFAB 足球 68–70cm/410–450g；FIFA 2m 回弹 e≈0.79–0.88；玻璃杯空重/尺寸有产品例但 e/摩擦多为低置信。
- 14 核心模板（5 动态物体 + 4 桌面 + 5 地面）+ 3 扩展；48 集 class pilot QA 48/48 接受，但 **QA 通过 ≠ 参数真值正确**。
  **class 暂不进 schema**（只作采样键；要进需 `STATIC_DIM` 扩宽、重生成/重训、leave-one-class-out）。
- 摩擦是 **object–surface pair**；当前 ground friction=0 + MuJoCo max 规则 → 有效 μ=max(0,f_body)=f_body，
  所以把 pair μ 写进动态体即可；若地面材质要进 static，需 ground friction 非0并重训。damping 仍为死通道。
- **玻璃杯破裂当前不支持**：只能做不可碎刚性近似（低能量）或只做 OOD；空心杯同质量实心圆柱的转动惯量也偏大。
- 视频/图片：不要抓 YouTube；用 COCO (`sports ball`; COCO-Stuff floor) + LVIS (`basketball`, `soccer ball`, `glass`, `dining table`)
  + 自渲染 MuJoCo 合成数据；它们都没有 ENTIA 的 3D/物理/contact 标签。详见 `runs/VIDEO_DATA_2026-12-20.md`。

### 8.4 class-conditioned MuJoCo pilot（已完成，2026-12-20）

- `vwmodel/factory/class_scenes.py` + `tools/gen_class_pilot.py` 读取 `configs/physics_priors.json` 生成：
  **1,320 请求 → 1,257 accepted（95.2%）**，seed 300M 起，与 v11/v12 零交集，`data/shards_class_v1`。
- 8 class × 9 surface（5 floor + 4 table）× `drop` / `slide` = 1257 集；class/material/mode/drop_height
  在 manifest sidecar，**schema 仍 1.1、36 维不变**。
- `best_v12` 的 class 切片探针（4/class，h60，未heldout过滤）总 **12.79**；soccer_ball 27.71、basketball 20.21 最难，
  玻璃杯/书/砖 6.95–10.97。详见 `runs/CLASS_PILOT_2026-12-20.md`、
  `runs/bench_fast_class_ood_slices.json`。
  ↳ 真正 heldout (111 集) best_v12=10.711；class-specialist=8.546（−20.2%）。
- 玻璃杯仍是不可碎刚性近似（低能量）；damping 仍 0；未加 class 输入字段。
- **AI 视频**（用户生成后给看）：只做感知/定性，不做物理真值；可复制提示词见
  `runs/VIDEO_PROMPTS_2026-12-20.md`。

### 8.5 MIX1 混合训练（NO-GO，2026-12-20）

- `data/shards_mix1`：v11×1 + v12×3 + class×4 = 128,974 集 / 208 hardlink shards；同 stageA/同 stageB 配置 400 步。
- 冻结 horizon60 h60 **9.881→10.119（+2.41%）**、h120 early h60 10.636→11.129（+4.64%）、
  v12 切片 18.24→19.44、class 切片 12.79→12.15（非heldout，含train；真heldout见 8.6）。
- **不替换 best_v12**；说明简单上采样新数据在 400 步 stageB 预算下挤掉旧精度且没学会新轴。
  后续需：stage1 阶段混入 / 更低 LR 课程 / adapter 或分域 head / 逐轴 gate，而不是直接把新数据重复塞进 stageB。

**MIX1 stageA→stageB 也试了（NO-GO）**：从 `best_v11` 起在 mix1 上跑原 stageA（500 步 h4→16），
冻结 10.542→10.562（+0.18%），**class OOD 14.53→11.36（−21.8% 正信号）**，v12 OOD 18.68→19.87（+6.4%）。
再从 mix1_stageA 跑 stageB（400 步）：冻结 9.881→10.199（+3.23%）、h120 11.231（+5.59%）、
v12 OOD 19.52（+7.0%）、class OOD 11.60（−9.3%）。
→ 两阶段都混入仍不敌 best_v12；**class 数据有效，v12 hard axes 需单独干预**（按轴分组/adapter/更长课程）。
详见 `runs/MIX1_STAGEA_2026-12-20.md`。

### 8.6 真实 heldout 纠正与 class-specialist（2026-12-20 晚）

- **口径纠正**：此前 v12/class “OOD slices” 未按 ShardDataset split 过滤，对 mix 模型约 90% 是 train。
  统一改用 `crc32(family:seed)%100 >= 90` 的 heldout（v12 168 集、class 111 集）。
  详见 `runs/HELDOUT_AUDIT_2026-12-20.md`。
- 真 heldout：**best_v12** v12 16.643 / class 10.711；mix1 stageB 17.004 / 10.214；
  mix1 stageA 17.278 / **9.451（class −11.8%）**；mix1 stageA→B 16.941 / 9.804。
  → class 泛化改善真实但比非 heldout 小；v12 轴仍 +1.8~3.8% 变差；**best_v12 仍通用最佳**。
- **class-specialist**：`runs/class_stageB/ckpt_final.pt`（从 mix1 stageA，只用 class 数据 stageB 250 步）。
  heldout class h60 = **8.546（vs best_v12 −20.2%）**，但旧冻结 14.807、v12 heldout 19.721 → 仅 class 专用。
  逐类：glass_cup_small 9.63→3.77、glass_cup_large 7.54→4.74、book 9.00→5.02、brick 6.96→4.64 有效；
  **basketball 16.94→17.24、soccer 21.05→21.19 没改善**。
- 可展示的效果 = class 专用模型；要同时保留通用能力需要 adapter / 分域 head / 路由，不能直接换通用 best。

### 8.7 LoRA adapters on frozen best_v12（2026-12-20）

- `vwmodel/models/lora.py` + `tools/train_lora.py`：25 个 MLP/readout Linear 套 rank16 零初始化 LoRA
  （193,312 可训 / 1,885,223 总）；base 冻结。零初始化等价 ~5.7e-6，merge 等价 ~5.0e-6。
- **class LoRA**（`runs/class_lora_s1`，300 步）：heldout class **10.711→9.102（−15.0%）**；
  开启 adapter 时旧冻结 14.625 / v12 19.816 → 这是**可开关的专用 adapter**；adapter off 仍是
  `best_v12`（9.881 / 16.643 / 10.711）。逐类：玻璃杯 small 9.63→4.23、book 9.00→5.77、brick 6.96→5.25；
  **basketball 16.94→18.69、soccer 21.05→22.03 仍更差**。
- **v12 LoRA**：v12 heldout 16.643→17.569（+5.6%）、旧冻结 9.881→10.633 → **无效，不做**。
- 对比：class-specialist（全量微调）8.546 最好但旧冻结14.8；class LoRA 9.102 轻量/可开关/保留通用 best。
  **通用 best 仍是 best_v12**；详见 `runs/LORA_2026-12-20.md`。
- **class 路由（2026-12-20）**：basketball/soccer 用 base，其余 6 类用 class 模型 →
  LoRA 路由 **8.734**（−18.5%）、specialist 路由 **8.485**（−20.8%）；通用仍用 best_v12。
  `vwmodel/api.py::RoutedWorldModel`；ball-only LoRA 失败（17.36/20.87 基本没动）；
  详见 `runs/ROUTING_2026-12-20.md`。
- **停课重置后续训**：固定 best 的最终课程 `h30/p.15`、lr5e-6 100 步 → frozen 9.956（+0.76%，
  远小于重置课程的 +2.4%），但仍无提升；mix1 固定 h30 10.046；v12-only 10.666 / v12 heldout 17.785；
  soup 最好 9.854（−0.27%，CI 含0）；3-model ensemble 9.849（−0.32%，未逐集CI）。
  → **均不升级 best**；详见 `runs/POSTTRAIN_2026-12-20.md`。

### 8.6b 单模型联合训练（2026-12-20，有 tradeoff）

- task arithmetic 插值只是 tradeoff（α=0.1：frozen9.999/class10.266；α=0.5：11.426/8.829；无 α 同时近 9.88/8.5）。
- **单模型联合微调**：v11 + class×20（class占21%）从 best_v12，固定 h30/p.15、lr5e-6、150步：
  `runs/joint_class_v11_s2/ckpt_final.pt` → frozen **9.989（+1.10%，CI[−0.37,+2.55]%）**、
  h120 23.227（+1.13%）、v12 heldout16.734（+0.55%）、**class heldout 9.102（−15.0%）**。
  class×50（`joint_class_v11_s1`）→ 10.094 / 9.050。
- 结论：**可以训练到一个模型下**；s2 是单模型均衡候选（不是新通用最佳；通用仍 best_v12 9.881）。
  详见 `runs/JOINT_SINGLEMODEL_2026-12-20.md`。

### 8.8 best_v13 — 四路 model soup（2026-12-21，小幅显著提升）

- 组件（等权 1/4）：best_v12 + p5_acted4_stageB + post_v11_h30_s1 (9.956) + post_v11_h30_p0_s1 (9.944)
  → `runs/loop/best_v13/ckpt_final.pt`（`runs/soups/soup_s4.pt`，sha256 `28ce0440…7b161`）。
- frozen horizon60 h60 **9.814 vs 9.881（−0.67%，CI [−1.08,−0.27]%，54胜18负）**；
  frozen h120 early h60 10.573、h120 22.820；audit102 h60 13.327、h120 29.953；**15/15 hard PASS**。
  audit h120 CI [−2.17,−0.21]%，audit h60 CI 含0；h24/v12 heldout/class heldout 大概持平或略差
  （v12 16.653、class 10.752）。→ 小改进，**best_v13 成为新 best**；best_v12 留作上一版。
- 证据：`runs/VERIFICATION_SOUP_S4.md`、`runs/loop/best_v13/score.json`、`compare_soup_s4_*.json`。
