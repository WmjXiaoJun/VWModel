# 2026-12-18 ENTIA 实验日志（可复现）

工作目录 `D:\BaiduSyncdisk\wmj_work\XJ\VWModel`，数据 `data/shards_v11`（schema 1.1）。
统一评测：`tools/bench_fast.py` = 72 个冻结 episode × 3 个等距窗口（horizon=120 时窗口 = [0,4,7]），
指标定义与 `vwmodel.eval.core_bench.bench` 一致（对 t=1..h 的 mask 实体求 MPJPE）。
“early-window” h6/h24/h60 都从 episode 开头起算；正式 per-h 对比见 `runs/ARCHITECTURE_REVIEW.md §5.1`。

## 0. 基线（`runs/loop/best_v11/ckpt_final.pt` = `runs/ft_longhz/ckpt_final.pt`，sha256 前缀 667E2344C694478A）

`runs/bench_fast_base.json`（与旧 `core_bench --windows 3` 完全一致，验证了快速实现）

| 指标 | h6 | h24 | h60 | h120 |
|---|---:|---:|---:|---:|
| MPJPE (cm) | 0.268 | 2.490 | 11.114 | 24.320 |

- 版本事实：`best_v11` 与 `ft_longhz` 是同一份权重；`runs/core_longhz.json` 的 12.483 与
  `runs/bench_v2_best_v11.json` 的 11.114 的差别是**窗口协议变化**，不是两个模型。
- 之前记录的“长视界方向 A 失败”因此不成立；本日才第一次用非饱和损失小步试验（结果见下）。

## 1. 损失小步试验（全部从 best_v11 热启动，非完整收敛）

| run | 配置（关键项） | step | h6 | h24 | h60 | h120 | 结论 |
|---|---|---:|---:|---:|---:|---:|---|
| `lh_huber_v1` | Huber δ=1, uniform, σ√h, h16→60, lr5e-5, 1200 计划 | 100 | 0.309 | 2.968 | 13.089 | 31.083 | 退化；高 p 阶段 rot/ang 主导 |
| `lh_v2` | Huber δ=4, uniform, α=.75, h60→120, lr2e-5, 600 计划 | 100 | 0.339 | 3.392 | 14.123 | 30.375 | 退化 |
| `geom_v1` | legacy loss, h24→60, lr3e-5 同用于 geom, γ=.98, 500 计划 | 100 | 0.364 | 3.488 | 15.419 | 38.013 | 退化；gate 仅 -0.00055 |
| `geom_v2` | legacy loss, h24→60, backbone1.2e-5, geom5e-4, gate=0, 300 计划 | 50 | 0.288 | 2.985 | 12.858 | 28.047 | 退化中 |
| `geom_v2` | 同上 | 100 | 0.297 | 2.725 | 11.820 | 26.685 | h60 +6.3%，配对 CI [0.24, 1.17] 跨正 → 仍差于基线；gate 仅 -0.0107 |
| `geom_v3` | legacy loss, h24→60, **冻结 backbone**, 仅 adapter, geometry 输出层零初始化, geom-lr3e-4, 300 计划 | 50 | 0.287 | 2.564 | 11.110 | 24.939 | h60 基本持平；h24 +3.0% |
| `geom_v3` | 同上 | 100 | 0.274 | 2.553 | 11.286 | 25.563 | h60 +1.5%，配对 95% CI 含 0；h120 +5.1% |
| `geom_v3` | 同上；`ckpt_last.pt` 是 step150 | **150** | **0.261** | **2.489** | **11.252** | **25.022** | h60 +1.2%（配对 CI [-0.20, +0.49]）；h120 +2.9%；整体 no-go |

`geom_v3` step150 的配对差值（72 场景，10000 次 bootstrap；`runs/compare_geom3_150_h60.json`）：

| 族 | h60 baseline | h60 geom_v3 | 变化 |
|---|---:|---:|---:|
| collision | 6.358 | 7.150 | **+12.5%** |
| freefall | 17.671 | 16.409 | **−7.1%** |
| pile | 19.048 | 18.771 | −1.5% |
| ramp | 8.784 | 8.245 | **−6.1%** |
| scatter | 10.790 | 11.882 | **+10.1%** |
| stack | 4.035 | 5.056 | **+25.3%** |

解读：**静态支撑族（freefall/ramp）出现了预期方向的改善**（h120 ramp −10.4%），但 dynamic-contact /
acted 族（collision/scatter/stack）退化，整体 h60 没有净收益；且 12 场景/族的小样本可能含噪声。
因此 **P1a 当前整体未过 Go（要求 h60 ≥5% 且 CI 不跨 0）**；不应把 step150 当新最佳。
下一步应先做单变量消融（只保留 14 维静态支撑特征 / 只对 passive body 启用），再决定是否做 P1b
PairBlock；不要直接部署该 adapter。

### 静态支撑单变量消融（`runs/geom_v3_static`，`--geom --geom-static-only --freeze-backbone`）

只保留 14 维静态支撑特征，动态邻居 15 维置零；其余配置与 geom_v3 相同（h24→60，geom-lr3e-4，
220 步，`ckpt_last.pt` 为 step200，`ckpt_final.pt` 为 step220）。

| step | h6 | h24 | h60 | h120 | h60 配对变化（10000 次 bootstrap） |
|---:|---:|---:|---:|---:|---|
| 50 | 0.285 | 2.536 | 10.968 | 24.790 | — |
| 100 | 0.279 | 2.536 | 11.333 | 25.145 | +1.97%，CI 含 0 |
| 150 | 0.282 | 2.549 | 11.222 | 24.945 | +0.97%，CI 含 0 |
| **200**（`ckpt_last.pt`） | **0.265** | **2.419** | **10.906** | **24.197** | **−1.87%，95% CI [−3.88, +0.17]%** |
| 220（`ckpt_final.pt`） | 0.255 | 2.420 | 10.989 | 24.201 | −1.13%，95% CI [−3.43, +1.26]% |

step200 分族：freefall **−9.1%**、pile **−2.6%**、collision +1.6%、ramp +0.1%、scatter +1.1%、stack **+15.7%**；
h120 24.197（−0.5%，CI 含 0）。  
**结论：去掉动态邻居特征后整体退化基本消失，是目前最接近提升的配置（h60 最佳 −1.87%，72 场景中 46 胜 26 负），
但配对 95% CI 仍跨 0，未达到“≥5% 且 CI 不跨 0”的 Go 判据 → 不替换发布模型，不再继续 P1a；转 P2。**
`runs/bench_fast_geom3_static_200.json`、`runs/compare_geom3_static_200_h60.json` 为原始数字。

**原因记录**：`geom_v1/v2` 的 gate=0 使 `geom_nn` 自己拿到零梯度， scalar gate 只能以 lr 缓慢爬升；
100 步时几何项实际几乎没被用上，所以这段主要是“在已收敛权重上继续微调”的退化。
据此把初始化改为 **zero-init 最后一层 + gate=1**（仍是严格等价热启动，但最后一层从第 1 步就有梯度），
并加 `--freeze-backbone` 做只训 adapter 的干净探针（`runs/geom_v3`）。

## 2. 几何特征实现（`vwmodel/models/pair_features.py`）

- 输入只来自现有状态：pos/quat/static half/type/friction、linvel、gravity；不使用真值接触标签。
- 每个动态实体输出 29 维：
  - 静态支撑 14 维：最近 OBB 的 gap、法线（i 局部系）、接触力臂、力臂×法线、摩擦、重力·法线、相对法向速度、软接触计数；
  - 动态邻居 15 维：最近邻居 gap、法线、力臂/力矩、相对速度、质量比、软接触计数。
- `WorldModel(use_geom=True)`：`tok += geom_gate * geom_nn(g)`；无几何 ckpt 可通过 `strict=False` 热启动，
  初始输出与基线数值一致（测试 `tests/test_pair_features.py`）。
- 训练：`stage2 --geom --geom-lr ... [--freeze-backbone]`，`cfg.use_geom` 记录。

## 3. 评测/管道修复（本日）

- `core_bench`: 移除 Python `hash()` 的随机窗口；默认 root 改 `data/shards_v11`；3 等距窗口；输出
  `by_family`、`per_episode`、窗口 std；schema 自动激活。
- `report.load_model`: 按 `entity_in.0.weight` 自动切换 schema 1.0/1.1（修 CLI 直接 load 1.1 ckpt 的
  35 vs 36 维错误）。
- `ShardDataset.sample`: `start=` 显式窗口；`stride=None` 默认取 `self.stride`（修 `--stride!=1` 静默
  训练在 stride1 的 bug）。
- `counterfactual`: ref/cf 固定 `start=0` 同一时间窗。
- `rollout`: contact F1 汇总所有 batch 的全部步（旧实现只取最后一个 batch 前 5 步）。
- `stage2`: history 每 log 落盘；cfg 记录 use_geom；old `best_v11` 无 use_geom 时保持默认 false。
- 新增 `tools/bench_fast.py`（只读 72 条 episode，秒级）、`tools/compare_bench.py`（配对 bootstrap）。
- 单测：`tests/test_losses.py`（旧 clamp 晚视界零梯度 / 新 Huber 有梯度 / uniform 权重 / α 尺度）；
  `tests/test_pair_features.py`（地面 gap≈0、法线 +z、力臂 -z、动态邻居 gap、mask、零输出层热启动与首步梯度）。

## 4. geom_v3：冻结 backbone，只训几何 adapter

- 配置：`--geom --freeze-backbone --geom-lr 3e-4 --h-start 24 --h-end 60 --p-start .8 --p-end .1 --gamma .98 --steps 300`。
- 目的：排除“再次微调 backbone 造成退化”的混淆，直接检验几何特征有没有可学习的修正信号。
- 结果：step150 冻结 backbone 后 h60 11.252 cm（相对 11.114 +1.24%，配对 95% CI [−0.20, +0.49]）；
  h120 25.022（+2.89%，CI 含 0）；per-family 见 §1。gate≈0.99、最后层权重范数≈0.2（adapter 已真正
  参与计算，不是 gate=0 的假训练）。
- **结论：P1a（静态+动态几何一次性加入）整体未过 Go；但 freefall/ramp 的改善支持“静态支撑几何”
  这个子方向值得单独消融。**

## 5. 下一步（基于两轮 adapter 结果）

- P1a/P1a.1（含静态支撑）都未过 Go：不再继续 additive 几何 adapter，也不上 P1b/P3。
- **转 P2**：先改 `core_bench`/`tools/bench_fast.py` 为固定物理帧口径并支持 `--stride`，
  再做 `--stride 2` 两阶段微调；判据 h60（固定物理帧）≥8–10% 改善、h24 退化 <5%。
- 同时可做 P5 单变量：输入白化、dynamic-only loss 分母、support-gap/penetration、clip_floor 推理消融。
- 长视界损失只在补齐短视界 anchor / horizon mixture 与按 teacher_prob 调权后再试一次。
