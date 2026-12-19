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

---

## 6. P5 单变量消融（2026-12-19 晚）

所有 P5 均从 `runs/loop/best_v12/ckpt_final.pt` 出发；训练用同样 stride=2、
`h 8→30, 300 步, lr2e-5, gamma .98, p .85→.15, contact .35`，只改一个变量。
评测仍在 `best_v12` 与候选都匹配的偶数物理帧网格上。

### 6.1 dynamic-only loss 分母：NO-GO

改动：`dynamics_loss` 的 `mask` 只保留 dynamic 实体（static 误差恒 0 但曾进分母）。实现：`--dynamic-loss`。

| 评测 | best_v12 | p5_dynloss | 变化（配对 95% CI） |
|---|---:|---:|---:|
| horizon=60 全窗口 h60 | 9.881 | 10.163 | **+2.86%** [CI +0.10,+0.46cm]，21 胜 51 负 |
| horizon=120 early h60 | 10.636 | 11.080 | **+4.17%** [CI +0.04,+0.83cm]，23 胜 49 负 |
| horizon=120 early h120 | 22.968 | 24.301 | **+5.80%** [CI +0.48,+2.15cm]，18 胜 54 负 |

结论：把 static 从分母去掉（等价提高 static 多场景的损失权重）在该学习率下变差，**不采用**。
但注意：之后补的 control（同配置续训 300 步、不动 loss）final = h60 10.138，与 dynamic-only 的
10.163 几乎相同（差 +0.25%），h120 early h60 = 11.060 vs 11.080 也几乎相同。
**所以 dynamic-only 的净效果≈0；上面相对 best_v12 的退化主要来自“继续训练 300 步”的漂移，不是分母改动。**
（原分母已经含 weighted mask；所谓"entity_weight 未归一化"并不成立——权重分子/分母都乘了权重，
 只是 acted 实体占权重份额；这一点在 P5 复查时确认。）

### 6.2 clip_floor 推理投影：NO-GO

改动：推理时把 z 低于 `half_z*0.9` 的实体抬回、vz 截断。实现：`bench_fast --clip-floor`。

| 评测 | best_v12 | clip_floor | 变化 |
|---|---:|---:|---:|
| horizon=60 h60 | 9.881 | 11.345 | **+14.82%**，5 胜 67 负 |
| horizon=120 early h60 | 10.636 | 11.985 | **+12.68%**，5 胜 67 负 |
| horizon=120 early h120 | 22.968 | 24.530 | **+6.80%**，10 胜 62 负 |

原因明确：`clip_floor` 把 "z=half_z" 当全局地面，对 ramp / table / shelf / stairs 的支撑高度是错的，
也破坏了正常的落地弹跳。**不做**。

### 6.3 acted-weight 4 vs control（续训 300 步）

- `p5_dynloss_s1` 的 run 同时有 300 步续训，所以为了判定“动态权重改动的净效果”，再跑了一组
  **完全相同的 control**（`runs/p5_control_s1`, acted=20）和 `runs/p5_acted4_s1`（acted=4）。
- **control 最终**：h60 (horizon60) **10.138** vs best_v12 9.881（+2.61%，配对 CI +0.06~+0.44 cm）；
  horizon120 early h60 **11.060** vs 10.636（+3.98%），h120 24.489 vs 22.968。
  → 在 `best_v12` 之后再训练 300 步本身会漂移变差（`best_v12` 是 stageB 的 near-sweet-spot）。
- **acted4 final**：horizon60 h60 **10.031**、h24 3.263、h6 .685；horizon120 early h60 **10.861**、
  h120 23.995、h24 2.506、h6 .348。
  - 对 control：h60 full **−1.05%**（配对 95% CI [−1.63,−0.45]%），50 胜 22 负；
    h120 early h60 **−1.80%**（CI [−3.19,−0.44]%），48 胜 23 负。→ 降低 acted 权重**确实缓解了续训漂移**，是真实的小幅正信号。
  - 对 best_v12：h60 full **+1.53%**（CI [−0.21,+3.19]%），h120 early h60 +2.1%，h6 .348 vs .345、h24 2.506 vs 2.481、h120 23.995 vs 22.968 都略差。
  - **结论：acted4 优于 control，但没有超过起始的 best_v12，因此不替换新最佳。**
    它说明 20× acted 权重可能偏大；但“从 already-tuned best_v12 再训 300 步”的漂移更大，需要更小 LR / early-stop 才能验证净收益。

### 6.4 P5 第一轮总结

| 变量 | 结果 |
|---|---|
| dynamic-only loss 分母 | 相对 control ≈0（10.163 vs10.138）；相对 best 退化 → 不做 |
| clip_floor 推理投影 | h60 +14.8% / h120 +6.8% → 不做 |
| acted-weight 4 | 优于 control（h60 −1.05%，CI 不含0），但仍差于 best_v12 +1.53% → 不采用 |

**best 仍是 `runs/loop/best_v12/ckpt_final.pt`。** 这轮最大的教训：`best_v12` 后再续训 300 步本身会漂
~2.6%；以后任何 P5/新损失的对比必须有**同配置 control + 同起点**，并优先用更低 LR / early-stop。

### 6.5 P5 第二轮：低 LR（5e-6，150 步）复验 acted4

因为第一轮的 control 在 lr2e-5/300 步下漂 +2.6%，用 `best_v12` 起点照旧只改 acted 权重，换成
`lr 5e-6`、`150 步`，并配同配置 control：

| 模型 | horizon60 h60 | horizon120 h60 | horizon120 h120 | 备注 |
|---|---:|---:|---:|---|
| best_v12 | **9.881** | **10.636** | **22.968** | 当前最佳 |
| control low-LR | 10.120 | 11.178 | 24.099 | 相对 best +2.42% / +5.09%（CI 均正） |
| acted4 low-LR | 10.065 | 11.111 | 23.867 | 相对 control −0.54% / −0.60%（CI 不含 0）；相对 best +1.87% / +4.5% |

- acted4 的“相对 control 改善”在两次训练预算下都复现（−1.05% / −0.54%），说明 **20× acted 权重确实偏大**。
- 但**低 LR 仍没消除续训漂移**（control 仍 +2.42%）；acted4 的最好结果 10.065 仍没有超过起始 best_v12。
- 结论：**P5 第二轮不采用 acted4；`best_v12` 保持最佳。** 若继续验证 acted4 的净收益，必须从
  **stageA（`runs/stride2_s1/ckpt_final.pt`）** 开始跑完整 stageB（而不是在已收敛的 best_v12 上续训），
  或者先解决“从 best 续训必漂”的检查点选择/学习率问题。

### 6.6 输入白化（fold weights）——被识别为 Adam 下的 no-op

- 实现：`WorldModel(..., input_norm=True)`；`input_scale` 把 half×16、pos/1.8094、lin/1.3362、
  ang/4.0110、action/20；stage2 加载旧 checkpoint 时把 scale 折进 `entity_in[0].weight`，
  **初始输出与 stageA 完全等价**（实际数据最大差 ~3e-7）。
- 因此从 stageA 用 `--input-norm` 跑完整 stageB：`runs/p5_inputnorm_s1`。
  **与作对照的 `runs/stride2_s2`（原 stageB）逐 step 比对 val loss：13 个已匹配 step 全部相同到 3 位小数**
  （例如 step20 .722/.722、step140 .626/.627、step280 .744/.743）。
- 原因：这是对同一函数的**参数重参数化**（输入乘 s、第一层权 /s），Adam/AdamW 对每参数梯度尺度
  近似不变；fold 没有改变优化问题。只有 weight decay 对参数尺度的极微小差异。
- 该 run 因与并行 data-scout 探针抢内存，在 step280 左右 OOM；已从 step250 备份 `ckpt_step250.pt` 续训，
  但确认 no-op 后主动停止（`p5_inputnorm_s1_resume` 也停止）。
- **结论：fold-equivalent 输入白化不能作为“输入白化能涨点”的证据，不算一个有效实验；不采用候选。**
  若真要做输入正则，需要**非仿射**改动（LayerNorm/非线性 action/asinh/从零重训），并另起 stageB 对照。
  `--input-norm` 保留为实验开关，不宣称收益。

### 6.7 acted4 从 stageA 完整 stageB（同起点、同种子，仅 acted weight 20→4）

为排除“在 best 上续训漂移”，从 `runs/stride2_s1/ckpt_final.pt` 按 `best_v12` 完全相同的 stageB 配置
（400 步、h8→30、lr2e-5、p .85→.15、gamma .98、stride2）只把 `acted_weight` 20→4。

- 训练期 teacher-forced val loss 在每个日志 step 都低于 best_v12 的轨迹（如 step20 .684 vs .722、step120 .673 vs .716、step180 .660 vs .775）；
- **但 benchmark 最终基本持平**：
  - horizon60 h60：9.865 vs 9.881（−0.16%，配对 CI [−0.71,+0.42]%），42 胜 30 负；
  - horizon120 early h60：10.687 vs 10.636（+0.47%，CI 含 0）；h120 23.078 vs 22.968；h24 2.511 vs 2.481；h6 .333 vs .345。
- **结论：acted4 完整 stageB 与 best_v12 统计等价，没有超过**；不替换新最佳。
  val loss 更低不代表 rollout 更好——这也是之后不能拿 teacher-forced val loss 选模的直接证据。

### 6.8 P5 全轮总结（2026-12-19/20）

所有 P5 候选（dynamic-only loss、clip_floor、acted4 续训低LR、acted4 完整 stageB、fold 输入白化）都没有超过
`best_v12`。**当前最佳保持 `runs/loop/best_v12/ckpt_final.pt`（ENTIA-3s2，stride=2）**。
P5 code flags 保留为实验开关；下一步应转向“更多不同数据的 P1 pilot”（见 `runs/DATA_SOURCES_2026-12-20.md`）
或非仿射输入/表示改动，而不是在 `best_v12` 上继续做 loss 微调。
