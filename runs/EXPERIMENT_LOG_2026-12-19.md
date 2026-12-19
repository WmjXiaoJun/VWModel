# 2026-12-19 验证 + P2 stride-2 实验日志

## 0. 今日两件事

1. 建立可复现的**模型验证闭环**（`tools/verify_model.py`、`runs/VERIFICATION.md`）并回答“是否 JEPA”（`JEPA_VS_ENTIA.md`）。
2. 完成 P2：把时间步长从 1 帧/次 改为 2 帧/次，修复后两阶段微调。**通过 Go，成为新最佳 `ENTIA-3s2`**
   （`runs/loop/best_v12/ckpt_final.pt`，stride=2）。“修复后”是关键：旧 `--stride` 结果全部作废，详见 §1。

---

## 1. 正确性验证（ENTIA-3 基线）

`python tools/verify_model.py` → `runs/VERIFICATION.md`，硬契约 **15/15 PASS**：

- checkpoint/schema：d=128、4 层、static_dim=15、**1,691,911 参数**（旧评审写 1,691,912 是数错 1）。
- 冻结 72 集全部在 val bucket 90–94，与 train (0–89) 不重叠。
- 静态体锁定、单位四元数(max|norm-1|=1.2e-7)、所有输出有限。
- 确定性：同输入重复 rollout 逐位相同。
- teacher-forcing rollout 与 `forward_window` 最大差 6e-8；免费 rollout 对“未来真值被破坏”零变化
  （**没有未来状态泄漏**）；masked padding 特征被改到 123/999 后有效实体输出零变化；实体置换等变 max 3e-7。
- action 改变预测（episode 41，max force 351N，max pos diff .915m）。
- fast zip 切片读与真实 npz 逐元素一致；`mpjpe_m` 与手算一致；基准 72 集逐项复现。

**统计精度与范围**：

| 评测 | h6 | h24 | h60 | h120 |
|---|---:|---:|---:|---:|
| 冻结 72 集 × 3 窗口，horizon=120 early-window | .268 | 2.490 | 11.114 | 24.320 |
| 独立审计集（17族×6集=102集，排除冻结72，3窗口） | .368 | 3.380 | **13.883** | 31.820 |

- h60 bootstrap 95% CI：冻结 [9.411, 12.917]，审计 **[12.121, 15.682]**。
- **审计集明显更难** → 冻结 72 集是特定子集，不能代表所有场景；对外必须同时报。
- OOD 单箱自由落体探针：z=5m→1s 预测 .095（解析 .095，恰好落地）；z=20m→1s 预测 14.709（解析自由落体 15.095），
  不证明 OOD 正确；模型只在训练分布内验证。
- **旧 7/7（h60=3.6 cm 等）不能引用**：旧 gate stride=4 时 `sample()` 忽略 stride，gate 的 h60 实际只覆盖约 15 帧。
  README/RESULTS 已加作废声明。

## 2. P2 stride-2：匹配物理帧的评测协议

**必须两侧同帧网格**：基线 stride1 与候选 stride2 都在偶数物理帧 2,4,…,h 上算（`--metric-stride 2`）。

| 协议 | ENTIA-3 stride1 | 说明 |
|---|---:|---|
| horizon=120 early，matched even grid h6/h24/h60/h120 | .321 / 2.633 / 11.330 / 24.524 | h60/h120 与全帧 11.114/24.320 不是同一口径 |
| horizon=60 全窗口，matched even h6/h24/h60 | .682 / 3.481 / 10.793 | 单独看 1 秒视界 |
| 审计集 102 集 matched even h6/h24/h60/h120 | .443 / 3.567 / 14.152 / 32.099 | |
| 零样本 stride2（v11 权重直接喂 stride2）h6/h24/h60/h120 | .709 / 6.953 / **19.707** / 36.374 | 必须微调 |

实现：`tools/bench_fast.py --model-stride/--metric-stride` 与 `vwmodel/eval/core_bench.py --stride/--metric-stride`；
`ShardDataset.sample` 使用 `self.stride`；`gt`/`pick` 按物理帧索引。**两套实现独立重算给出完全相同的 72 集逐集结果**
（`core_bench_stride2_*_h60.json` vs `bench_fast_*_h60*.json`，per-episode dict 相等）。

## 3. Stage A（`runs/stride2_s1`）

配置：从 `best_v11` 热启动，`--stride 2 --h-start 4 --h-end 16 --steps 500 --lr 3e-5 --gamma .98 --p-start .9 --p-end .15`。
（4–16 次调用 = 8–32 物理帧。）

| step | h24（horizon=24, matched even）baseline 2.870 |
|---:|---:|
| 100 | 3.294 |
| 200 | 3.141 |
| 300 | 2.880 |
| 500 final | —（horizon60 看下面） |

Stage A final 在 horizon=60 全窗口：h6 .701 / h24 3.410 / **h60 10.542** vs baseline .682/3.481/10.793。
h60 −2.323%，配对 95% CI [−4.94%, +0.50%]，51 胜 21 负 → 尚不显著，但方向已出现。
（`runs/bench_fast_stride2_s1_h60_final.json`、`compare_stride2_s1_h60.json`。）

## 4. Stage B（`runs/stride2_s2`）

配置：从 stage A final 热启动，`--stride 2 --h-start 8 --h-end 30 --steps 400 --lr 2e-5 --p-start .85 --p-end .15 --gamma .98`。
（8–30 次调用 = 16–60 物理帧。）

| 节点 | h6 | h24 | h60 | h120 | h60 配对变化 |
|---|---:|---:|---:|---:|---:|
| baseline horizon60 | .682 | 3.481 | 10.793 | — | — |
| stage B step300 | .693 | 3.352 | 10.365 | — | — |
| **stage B final (400)** | **.675** | **3.249** | **9.881** | — | **−8.456%，CI [−10.31, −6.63]%，67 胜 5 负** |

**最终模型 → `runs/loop/best_v12/ckpt_final.pt`**（sha256 `9abc42ec…`；cfg 含 `stride=2` 与完整训练元数据）。

### 4.1 horizon=60 全窗口（每族 h60，72 场景配对）

| 族 | baseline | stride2 | 变化 |
|---|---:|---:|---:|
| collision | 5.525 | 5.142 | −6.9% |
| freefall | 16.166 | 14.994 | −7.3% |
| pile | 23.300 | 21.566 | −7.4% |
| ramp | 9.196 | 7.774 | −15.5% |
| scatter | 7.445 | 7.318 | −1.7% |
| stack | 3.127 | 2.490 | −20.4% |

六个族全部改善（67/72 场景变好）。

### 4.2 horizon=120 early-window（同偶数帧）

| 指标 | baseline | stride2 | 变化（配对 95% CI） |
|---|---:|---:|---:|
| h6 | .321 | .345 | +7.5% |
| h24 | 2.633 | 2.481 | −5.8% |
| h60 | 11.330 | **10.636** | **−6.125%，CI [−9.58, −2.44]%，56 胜 16 负** |
| h120 | 24.524 | **22.968** | **−6.345%，CI [−9.99, −2.61]%，49 胜 23 负** |

分族 h60：collision 6.475→6.733 (+4.0%)、freefall 18.011→16.536 (−8.2%)、pile 19.440→17.527 (−9.8%)、
ramp 8.979→8.401 (−6.4%)、scatter 10.965→11.380 (+3.8%)、stack 4.113→3.241 (−21.2%)。
→ h6 与 collision/scatter 有回退；不是每族都更好。

### 4.3 独立审计集（102 集，排除冻结；同偶数帧）

| 指标 | baseline | stride2 | 变化（配对 95% CI） |
|---|---:|---:|---:|
| h6 | .443 | .491 | +10.8% |
| h24 | 3.567 | 3.432 | −3.8% |
| h60 | 14.152 | **13.453** | **−4.937%，CI [−9.29, −0.73]%，65 胜 37 负** |
| h120 | 32.099 | **30.304** | **−5.593%，CI [−10.10, −1.29]%，71 胜 31 负** |

分族（h60）：avalanche −24.4%、billiards −29.3%、bowling −9.4%、counterfactual −9.9%、domino −10.9%、
freefall −11.1%、furniture −7.4%、ledge −7.3%、pile −11.1%、shelf −3.1%、stack −4.4%、stairs −5.5%；
变差：collision +6.7%、gap +7.6%、ramp +3.9%、scatter +6.2%、table +20.2%。
→ 泛化方向与冻结一致，但**幅度比冻结小**（−4.9% vs −6.1%/−8.5%）。

### 4.4 新最佳上的硬契约验证

`tools/verify_model.py --ckpt runs/loop/best_v12/ckpt_final.pt --stride 2 --metric-stride 2 ... --no-audit`
→ **14/14 PASS**，含 stride=2 的静态锁定/单位四元数/确定性/等变/无泄漏/action 响应/基准逐集复现。
（审计单独在 §4.3；`runs/VERIFICATION_STRIDE2.md`。）

## 5. 判断与下一步

- **P2 Go 成立**：在不同窗口（horizon60 与 horizon120 early）和独立 102 集审计都同向，h60/h120 配对 CI 不跨 0。
- 代价：h6 在 early-window +7.5%、审计 +10.8%；collision/scatter 在 horizon120 +4%，审计 table +20%。后续应先把这些回退找回来。
- 下一步 P5（输入白化、dynamic-only loss 分母、support-gap/penetration、clip_floor 消融）以 `best_v12` 为基线，单变量。
- 旧 gate 的 7/7 已作废，不再用；新验收 = `tools/verify_model.py` + `tools/bench_fast.py` + `tools/compare_bench.py`。
