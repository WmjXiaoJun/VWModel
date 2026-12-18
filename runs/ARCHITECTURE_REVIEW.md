# ENTIA-3 架构评审与下一阶段路线

- 评审：architect（subagent，task-2） · 2026-12-18 12:38–13:10 · **只读评审**
- 范围：`vwmodel/models/*.py`、`vwmodel/train/{engine,stage2,losses}.py`、`vwmodel/data/dataset.py`、`vwmodel/eval/{core_bench,rollout,gate,counterfactual,report,metrics}.py`、`vwmodel/factory/{contact_label,scenes,spec}.py`、`README.md` / `RESULTS.md` / `NEXT_STAGE.md`、最近运行（`ft_longhz` / `wide_s1` / `wide_s2` / `loop`）。
- 未改 `vwmodel/` 生产代码、未训练、未占用 GPU 长跑；CPU 复现脚本在 `_tmp/arch_probe*.py`、`_tmp/bench_*.py`、`_tmp/*_probe.py`。
- 评审期间 lead 正在改 `train/losses.py`、`train/{engine,stage2}.py`（12:38–12:39，加入 Huber/uniform/sqrt 与 val `pos_scale` 修复）并跑了 `runs/lh_huber_v1`。本报告以该工作树 + `runs/bench_v2_best_v11.json` 为基线；历史数字只在说明“口径变化”时使用。
- 与 `runs/DIAGNOSIS_metrics.md`（diagnostician，task-1）互补：那份做误差结构/损失梯度审计，本报告做代码/架构评审与可证伪实验设计。两者在“静态支撑接触主导误差”“Huber+uniform+sqrt 过激”上相互印证。

---

## 0. 先纠正三个会影响路线决策的事实

### 0.1 `best_v11` 和 `ft_longhz` 是同一份权重，不是两代模型

- `runs/loop/best_v11/ckpt_final.pt` 与 `runs/ft_longhz/ckpt_final.pt` 字节完全相同：SHA-256 前缀 `667E2344C694478A`，6,806,410 B，mtime 2026-11-18 02:46。
- 所以“ft_longhz 实测 h60≈12.5 更差”和“best_v11 h60 11.4”是**同一组权重的两次测量**：

| 文件 | 日期 | h6 | h24 | h60 | h120 |
|---|---|---:|---:|---:|---:|
| `runs/core_longhz.json` | 11-18 02:48 | 0.384 | 3.051 | **12.483** | 27.717 |
| `runs/core_bench_latest.json` | 12-18 12:36 | 0.287 | 2.636 | **11.354** | 25.898 |
| `runs/bench_v2_best_v11.json`（当前 `core_bench`，3 窗口） | 12-18 12:40 | 0.268 | 2.490 | **11.114** | 24.320 |

（上表的 bench_v2 是 horizon=120 early-window 口径；per-h 口径见 §5.1：h6 0.377 / h24 2.741 / h60 10.598 / h120 24.320。）

- **结论：目前没有证据表明“长视界微调失败”。** `ft_longhz` 就是当前最好的 ENTIA-3。旧数字来自旧窗口协议（`core_bench` 在 11-16 → 11-18 → 12-18 改过三次）。正在跑的 `lh_huber_v1`（从 best_v11 续训 h16→60，Huber+uniform+sqrt，1200 步）才是第一次在非饱和损失下真正检验方向 A；**不要因为 12.5 这个旧口径数字放弃长视界**。
- 附带得出：任何跨日期的“提升”都要先核对测量协议；`runs/*.json` 中有多套 core 数字混在一起（`core_stable` / `core_longhz` / `core_bench_latest` / `bench_v2`），建议在报告中只引用同一协议的一列。

### 0.2 当前 `core_bench` 的“三窗口”默认用法不是同一把尺子

- `core_bench.bench(horizon=120, n_windows=3)`：窗口开始位置由 `horizon` 决定（`window_starts`）。72 个冻结 episode 全是 128 帧；`max_start = 128−1−120 = 7`，于是 3 个窗口是 **[0, 4, 7]**。同一轮的 h6/h24/h60 都只在 episode 开头 0..7 帧起算。3 个窗口近乎完全重叠（[0,120]、[4,124]、[7,127]，三者共有 113/128 帧），所以 `h120_std_cm = 0.347` 不是场景方差。
- 我用同一权重、同一 72 场景、同一 `n_windows=3`，把 `horizon` 设为 60（窗口 [0, 34, 67]）CPU 复现：**h60 = 10.598 cm**，逐场景 sd 7.68 cm、SE 0.905、bootstrap 95% CI [8.90, 12.36]；`--horizon 120` 的 h60 是 11.114 cm。by_family 差很多：pile 22.88 vs 19.05，scatter 7.32 vs 10.79，freefall 15.90 vs 17.67（见 §5.1）。
- **结论**：不要跨 horizon 混用 h6/h24/h60；建议主协议 = 对每个 h 单独 `bench(horizon=h, n_windows=3)`，保存逐场景误差做配对 bootstrap；或者在输出里明确标注“h6/h24/h60 来自 horizon=120 的 early-window 窗口”。README 的 11.4/26.4 不属于新口径；`bench_v2` 的 11.114 也只能叫“early-window h60”。按 per-h 3 窗口重测（§5.1）：h6 **0.377**、h24 **2.741**、h60 **10.598**、h120 **24.320** cm（h120 因为只能用 0..7 的 start，和 early-window 相同）。

### 0.3 72 场景比较的噪声量级（任何 A/B 的判据都要按这个定）

- 同一 h60 口径下逐场景误差 sd = 7.68 cm → 均值 SE ≈ 0.9 cm，非配对 95% CI 约 ±1.7–1.8 cm；诊断报告用 500 次窗口模拟得到跨窗口 sd：h60 ≈ 0.54 cm、h120 ≈ 0.78 cm。
- 所以**单次 72 场景、h60 差 1.1 cm 这种量级的差异基本是噪声**。任何 A/B 必须在同一批 episode/窗口上做**逐场景配对 bootstrap** 并报告差值 CI；独立比较只接受 ≥5–8% 且多族同向。`bench_v2` 里的 `h60_std_cm=0.156`（3 个窗口均值的 std）不能当不确定度用。

---

## 1. 已确认的问题清单（按严重度）

### 1.1 训练信号

**R1. [已确认，最高] `dynamics_loss` 的 clamp 饱和 + gamma 衰减把长视界梯度基本清零**
- 位置尺度 `sigma_pos_inc = 0.011824 m`，`cap=16` ⇒ 误差到 `4σ = 4.73 cm` 就饱和、梯度为 0。h60=11.1 cm / h120=24.3 cm 意味着 60–120 帧的位置项绝大多数在 cap 上。旋转在 0.2 rad（11.5°）、线速度在 5.34 m/s、角速度在 16.04 rad/s 处同样饱和（clamp 对四个通道都做）。
- gamma：stage1 默认 0.85、stage2 默认 0.9（loop 用 0.98）。γ=0.85, h=60 时前 30 步占 99.2% 的加权质量，后 30 步只占 0.76%，单步 60 的权重是第 1 步的 0.85^59 ≈ 6.8e-5；再除以 `(b*h)`，总 loss 尺度还随 h 乘 ~0.11。
- 证据（诊断报告，BPTT 实测）：61–120 步只占 loss 值的 0.065%、loss 层梯度份额 0.004%、参数梯度范数的 0.17%；pos 归一化误差在 61–120 步有 81.8% 元素饱和。`ft_longhz` 训练日志 h=60 时 pos 项 = 3.084，而 h=24 仅 0.09——不是“误差大所以 loss 大”，而是梯度已没了。
- 现状：lead 已在工作树加了 `loss_mode='huber'`、`horizon_mode='uniform'`、`horizon_scale='sqrt'` 并启动 `lh_huber_v1`（`--h-start 16 --h-end 60 --lr 5e-5 --gamma 1.0 --loss-mode huber --horizon-mode uniform --horizon-scale sqrt`）。**方向正确，但“纯 uniform + √h”过激**：诊断报告的离线反事实显示 61–120 带梯度份额升到 42% 的同时，最差 5 个 episode 会占 59.1% 的总 loss、前 24 步梯度份额从 96.5% 掉到 8.0%、总梯度范数放大 240×（clipping 后早期相对信号被淹没）；h6/h24 回退是预期。lead 现在看到的 13.1 cm（h60）与 rot/ang 主导与此一致。
- 建议（按诊断报告 §4.4，作为 `lh_huber_v1` 之后的 P0 校准，最多再 1–2 个实验）：
  - 尺度 `pos_scale(h)=σ_inc·(h+1)^α`、`rot_scale(h)=0.05·(h+1)^α`，**α≈0.75**（√h 不够：long 带仍 27.8% 饱和；α=0.75 时 5.5%），保留 **cap 8–16**（或 Huber δ≈4–6）作护栏；
  - **horizon mixture**：每 batch 从 {6,24,60,120} 抽，或阶段末加 h4–16、lr 1.5e-5 的短视界回炉；至少保留 `λ_short` 项；
  - **按 `teacher_prob` 分段校通道权重**：p=0.9 时 GT 注入使 pos 极小、rot 相对主导（lead 观察到的 rot/ang 主导），p→0 时 pos 才主导；不要用高 p 的失衡去全局提 pos 权重（诊断：p=0 时 pos 已占 68%）。
  - 验收 tripwire：h6 < 0.33 cm、h24 < 3.2 cm（回退 <5–10%）；h60 改善 > 0.5 cm、h120 > 0.8 cm，且**不是 1–2 个 pile 拉动的**（看 per-family，pile 改善同时 collision/scatter/stack 不退化）。
  - 同时把 `gamma/loss_mode/horizon_mode/horizon_scale/huber_delta/h_end/steps/lr` 写进 checkpoint `cfg`：目前 `best_v11` 的 cfg 不含这些，历史 ckpt 的损失口径不可审计（诊断报告也提到无法确认 `ft_longhz` 当时的确切 gamma）。
- 备注：`horizon_scale` 目前只缩放 pos/rot（`losses.py`），lin/ang 仍用原 σ；alpha=1.0 时诊断显示 linvel 会占 45%——**多通道尺度/权重需要一起校准，不能只改 pos**。

**R2. [已确认，已修一半] `evaluate()` 的 val pos 项用错尺度：绝对位置 σ=1.809 m vs 训练 0.011824 m，被压低 (1.809/0.0118)^2 ≈ 2.34×10^4 倍**
- 证据：`runs/v11_s1/history.json`：train pos 0.047，val pos `5e-05`；`v11_s2` 的 val loss 从 0.916 升到 0.957，同期模型在冻结基准上却变好。val loss 实际只由 rot/lin/ang 决定（rot 0.5×~1.6≈0.8，pos 贡献 0.0001）；按 val loss 选模会被误导。
- 现状：`engine.py` 12:39 已把 `pos_scale` / loss 参数传进 `evaluate`；`lh_huber_v1` 的 val pos 已变成 0.0056，量级正常。
- **剩余问题**：val 仍是 teacher-forced 的 15 或 60 步窗口，且每次 evaluate 抽的窗口来自 `ds._rng` 继续推进（R5）→ 每次 val 的样本不同。**不要用 val loss 做早停/选模**；建议固定一份 val 窗口，只报 rollout h24/h60。

**R3. [已确认，高] `--stride != 1` 的路径是坏的：`sample()` 的默认 `stride=1` 覆盖了 `ShardDataset.stride`**
- `ShardDataset.sample(self, i, window, stride: int = 1, start=None)` 只在显式传 stride 时生效；`__getitem__` 传了 `self.stride`，但以下调用都没传：
  - `stage2.py`：`tr.sample(int(i), horizon)` → **训练实际按 stride=1 采样**；而 `evaluate()` 走 `next_batch` → `__getitem__` → 按 `self.stride` → **同一 run 的 train/val 步长不同**（`--stride 4` 时 train 是 1 帧、val 是 4 帧）。`_rescale_dt` 只在 `__getitem__` 路径被调用，所以 glob[G_DT] 训练时永远是 1.0，而 `pos_scale` 却乘了 `tr.stride`。
  - `eval/rollout.py`（`ds.sample(int(i), horizon)`、`ds.sample(int(i), 1)`）、`eval/gate.py::per_family_rollout`、`eval/core_bench.py`（`ds.sample(ep_i, horizon, start=st)`）、`eval/counterfactual.py`、`train/stage3.py` 全都没传 stride。
- 影响：**11-15 之前 `examples/loop_train.py --stride 4` 的循环结果不可信**（那正是它写死 stride4 的时期）；现在 1fps 结果（stride 1）不受影响。任何 stride 2/4 实验必须先修这里——否则就是“假 stride”。
- 修法（两行）：`def sample(..., stride: int | None = None)` → `stride = self.stride if stride is None else stride`；或所有调用点显式传 stride。加测试：`ds=ShardDataset(...,stride=2)`，断言 `ds.sample(i,w)["glob"][...,G_DT]==2`、帧索引/长度为 2 步长；并确认 stage2 的 `pos_scale` 与实际步长一致。

**R4. [已确认，中] 反事实评测：ref / cf 分支不在同一个时间窗**
- `eval/counterfactual.py` 对 ref 和每个 cf 都调用 `ds.sample(i, horizon)`（`horizon=30`）。pairs episode 全是 128 帧 → `t_len > span` → 每次独立从 `ds._rng` 抽随机 start（[0, 97]）。于是 `pred_disp_ref` 与 `pred_disp_cf` 是在**不同物理时刻的窗口**上算的；“同初态改单参数”的前提被破坏，gt 侧同样。现有 gate 的 counterfactual ρ≈0.97 不能排除窗口差异的贡献。
- 修法：`ds.sample(ref_i, horizon, start=0)` 与 `ds.sample(cf_i, horizon, start=0)`；并测试 ref/cf 初始 state 相同。这是 gate 可信度问题，不是模型问题。

**R5. [已确认，中] 评测窗口的随机性绑在 `ds._rng` 上，与传入 seed / call 顺序强耦合**
- `ShardDataset._rng` 构造时 seed 0，每次 `sample(..., start=None)` 推进；`next_batch` / `make_batches` 的 rng 只控制 episode 下标，**不控制窗口 start**。
- 结果：`evaluate()` 每 20 步抽到不同 val 窗口（step 20 与 1400 不在同一集合）；`gate.evaluate_all` 先 `single_step_metrics` 消耗 ds 的 `_rng`，随后 4 个 horizon 的 `rollout_metrics` 继续消耗同一 ds 的 `_rng`，换 `n_batches`/调用顺序就换窗口；`make_batches(seed)` 并不能固定评测。
- 修法：给 `sample` 增加显式 `rng` 或 `start`；评测/验证用 `(family, seed, h, window_id)` 稳定哈希派生 start（同 `core_bench` 的 crc32 思路，但不要用 Python `hash()`）；固定一份 val 清单（如 512 个 scene×start）供所有 checkpoint 使用；训练仍随机。

**R6. [已确认，中高] core_bench 的 horizon 相关窗口 + 伪重复（详见 §0.2）**
- 建议：① 每个 h 单独 `bench(horizon=h, n_windows=3)` 出主表，不要从 h=120 的 run 引用 h6/h24/h60；② `bench` 返回逐场景 `(family, seed, start, h)` 误差 + 逐场景均值；加 `paired_bootstrap(a,b)` 给差值 CI（同场景同窗口配对）；③ 把 std 改为逐场景 sd / SE / bootstrap CI，h120 标注只有 1 个独立窗口位；④ 若要扩展基准，新增 24–36 个只用于 A/B 的场景，避免过拟合这 72 个（可选）。

**R7. [已确认，中] `rollout_metrics` 的 contact_f1 实际只统计最后一个 batch 的前 5 步**
- `eval/rollout.py`：`per_step_contact.append([... for k in range(0)])` 永远 append 空列表（列表因此为 truthy）；`contact_scores` 在 batch 循环内被每次覆盖，最后只剩最后一个 batch，且 `range(min(5,h))`。`cf1 = mean(contact_scores)` → gate 的 contact_f1 实际是“最后 16 条 × 前 5 步”。这正是 RESULTS 里 contact F1 在 0.87–0.95 大幅波动、不同 `n_batches` 不可比的原因之一。
- 修法：逐 batch、逐 step 累积 tp/fp/fn，最后聚合；输出 per-step contact F1。另：`contact_f1` 的 `off_diag` 只排除对角线，包含 static-static 对；`contact_loss` 的 `valid` 只 mask 实体、没有 off_diag，会训练 self 对为 0、包含 static-static 对——建议训练时也排除 self 对，使两者一致（影响较小）。

**R8. [已确认，中低] stage2 评估的是 online 权重，保存的是 EMA 权重**
- `stage2.py`：`ema.update(model)` 之后 `evaluate(model, va, ...)` 用 online model；`ckpt_*` 存 `ema.state_dict()`。`history.val` 不是被保存/评测的那个模型的指标。修法：evaluate 时用 EMA shadow 的副本（或同时报 online/EMA）。

**R9. [已确认，中低] 输入特征尺度完全没标准化；action 是原始牛顿值（最大 553 N）**
- `world_model.forward` 直接拼 `[static, pos, rot6, lin, ang, action*action_scale]`，不做任何归一化；`stats.json` 的 sigma 只在 loss 的 `channel_scale` 里用。
- 实测（shard 0 等）：pos rms 1.87 m（p99 8.0）、lin rms 1.58 m/s、ang rms 10.0 rad/s（p99 34）、static half/16 → 0.006–0.04、action 非零时 p50 10–224 N、p99 最高 535 N、max 553 N。`best_v11` 的 `cfg.action_scale=1.0`。第一层 `Linear(36,128)` 同时吃 0.006 与 553 的量级，只能靠一层权重硬扛。
- 且 `--action-scale` 没有 CLI 参数（`engine.py` / `stage2.py` 的 argparse 都没有），所有 CLI 训练都写死 1.0；历史 `action_scale=0.01` 的结论（RESULTS v2）不能直接套到当前 1fps 重训模型。
- 建议：输入白化（pos/σ_pos、lin/σ_lin、ang/σ_ang；static half 用米或 log；action 用 `asinh(F/20)` 或 `F/20`，另给 `F/m·dt` 通道），并在 cfg 记录。归入 P5 低风险项。

**R10. [已确认，低] 动力学 loss 分母含 static 实体；`entity_weight` 未归一化**
- 采样 shards（0/40/90/140/180）：每帧平均 8.85 个 valid 实体，其中 6.94 dynamic、~1.9 static；static 的预测恒等于 GT（误差=0），但分母 `n_valid` 仍计入它们 → 动力学梯度被稀释 ~1.28×（家具/table 族更重）。被施力实体 20× 的 `entity_weight` 也未归一化，使总 loss 量级随 acted 比例变化，与 contact_weight 的配比不稳定。
- 修法：pos/rot/lin/ang 的 `n_valid` 改成 dynamic-only 的实体数；`entity_weight` 除以均值（或改用相对权重）稳定尺度；接触项单独定义。

**R11. [已确认，低] stage2 全程没有 penetration 约束；`clip_floor` 只在推理可选且 benchmark 没用**
- `penetration_loss` 只在 stage1（pen_weight=0.05）；stage2（长 rollout）没有；`rollout(..., clip_floor=True)` 也不在 eval 使用。长视界穿地/穿桌会直接进 h120 误差（freefall/pile 的 h120 33.7/47.0 cm 是最大头）。
- 可做 5 分钟推理消融：`clip_floor=True` 看冻结基准 h120（注意 ramp/stairs/table 的支撑高度非 0，`clip_floor` 用 per-body half_z 作为地面高度，可能反而引入误差，需 by_family 看）。训练侧可把 `pen_weight`（或在 P1a 几何里算到的 support gap 的负部）加入 stage2。归入 P5(c)。

**R12. 检查过、不是 bug 的**
- `core_bench` 的 Python `hash()` 已清除：冻结列表 = 72 个 `(family, seed)`，全部匹配（tlen=128）；窗口用 crc32 `_stable_seed` 或按 horizon 的等距 start，不再依赖 PYTHONHASHSEED。当前确定性只剩 R6 的口径问题。
- `geodesic_angle` 在完全相同 quaternion 上平方后的梯度有限（0），不会 NaN（实测）。
- ISAB 的 key padding mask 正确（`mab1` 用 `~mask_y`；`mab2` 的 inducing 无 mask）；全局 token 作为额外 key 正确；padded 实体不进入 loss（`entity_mask`）。
- 数据自 2026-11-16 18:31 未变；`best_v11` schema 1.1（15 维 static），d=128/4 层/8 head/inducing 32，**1,691,912** 参数。
- `contact_label` 的 shape-aware 标注在训练 loss 中按 entity_mask 排除 padding pair（未 mask 时每帧 263 对全部来自 padded zero-half 体；mask 后 valid 对约 7.1 对/帧）。
- `ShardDataset.sample(start=...)` 的越界 clamp 正常；`window_starts` h=120 时 max_start=7 是数据长度使然（不是 bug，但决定了 R6）。
- `best_v11` 的 `cfg` 不含 gamma/loss_mode/h_end/optimizer 等超参 → 审计困难（建议补，不是 bug 级）。

---

## 2. 误差结构：下一刀该砍哪里

（数据来自 `runs/bench_v2_best_v11.json` 与 `runs/DIAGNOSIS_metrics.md`；两者口径不同，但方向一致。）

1. **多接触、无外力族主导**：`bench_v2` 的 h60/h120（cm）：pile 19.05/47.00、freefall 17.67/33.75、scatter 10.79/17.41、ramp 8.78/24.82、collision 6.36/13.02、stack 4.04/9.92。诊断报告（start=0，120 步累计）：pile 占 h120 MPJPE 误差质量 58.3%、平方误差能量 81.0%；最差 5 个 episode（全是 pile）占 h120 误差质量 33.2%、平方误差 65.8%。`ramp` 官方 28.27 cm 被静态斜坡“稀释”，只算动态实体是 56.54 cm（六族最高）。freefall 是 2–6 个刚体从 0.8–2.2 m 落下弹跳，也不是真“自由落体”。
2. **误差主体是“运动物体 + 仅静态支撑接触（地面/斜坡/桌面）”**：h120 时这类实体占 29.9% 的实体-步，却占 **58.2%** 的误差质量；与其它动态物体接触的实体仅占 20.2% 的误差（13.51 cm）；动态运动实体占 45% 的实体-步、77.6% 误差。**不是“body-body 接触”一个点的问题，长视界主体是滑动/滚动/落地/堆体间的持续运动 + 旋转**（h120 总体 rot 31.87°，pile 57.2°、freefall 46.8°；ramp 只有 13.1°→平移问题）。
3. **采样统计**（shards 0/40/90/140/180，64 eps × 7 frames）：平均 8.85 valid 实体/帧（6.94 dynamic），**7.11 对接触/帧**（dyn-dyn 1.51、dyn-static 5.18、static-static 0.41），**94.4% 的帧至少有 1 对接触**。每帧 pose 中大多数误差来自与静态支撑的接触——和诊断一致。
4. **架构缺口**：entity token 输入只有自身状态 + static；**没有任何显式 pair/支撑几何**（相对位置/距离/间隙/法线/相对速度/形状尺寸和）。ISAB 的 m=32 inducing 每个 MAB 把 N 个实体压到 32 个槽，pair 信息只能间接走全局摘要；`contact_head` 在最后一层之后才把 `(e_i+e_j, |e_i−e_j|)` 组成 pair 预测 logit，**即使训练了也不回灌到 dv**（best_v11 的 gravity_prior / action_prior / contact_friction 全为 False）。→ 把“支撑/接触关系”显式输入，是最直接的结构性补洞。
5. **时间结构**：每步 1 帧的自回归，接触序列对微小误差混沌；历史 round 4/5 stride 4 曾把 h60 从 19.7→8.35→3.58（旧口径）。当前 stride 路径坏了（R3），从未在冻结基准上正确重测。**若成立，这是比任何 loss 调参都大的时间杠杆**，但需先修 R3+重定固定物理帧口径（P2）。
6. **优化信号**：R1+R2 让长视界梯度几乎为 0 / 被错误监测；修完它们之后才轮得到架构。P1/P2 都应在修好的 loss 上验证；否则又是“没训练到”。

---

## 3. 五个可实施、可证伪的方向

> 记号：baseline = `runs/bench_v2_best_v11.json`（early-window 口径）：h6 0.268 / h24 2.490 / h60 11.114 / h120 24.320；72 场景×3 窗口。全窗口（horizon=h）基线见 §5.1。任何结果都要**逐场景配对 bootstrap**（同 episode 同 start），判据中的 % 均相对同批 control。
> 成本基准（实测）：3080Ti、B=16、N=32、1fps：`lh_huber_v1` 在 h≈17 阶段 **3.4 s/step**（含每 20 步 teacher-forced val）；h 到 60 更慢。600 步 stage2 ≈ 35–50 min；CPU 跑完全部 4 个 horizon 的冻结基准 ≈ 5 min（GPU 更快）。1.69 M 模型 + B16/N32 激活远小于 12 GB。

### P1（第一优先，新架构）：支撑/接触几何特征 + 物体对关系感知消息传递

**核心假设**：诊断显示 h120 误差的 58.2% 来自“仅与静态支撑接触的运动体”，20.2% 来自 dyn-dyn 接触，且旋转误差很大；当前模型没有任何显式的配对/支撑几何（相对位置、到支撑面的间隙、接触法线、相对速度、接触点相对质心的力矩臂）。把这些显式输入，并让实体间做关系感知消息传递，可降低 pile/ramp/freefall（及 collision/scatter）的 h60/h120，并改善旋转。把 contact head 的 pair token 只用于辅助 loss 而不回灌动力学，是明显缺口。

**改动范围 / 代码位置**
- **P1a（轻量，先做；只加特征，不动 attention 结构）**：新建 `vwmodel/models/pair_features.py`（纯 torch，可微，O(N²)），在 `world_model.py::WorldModel.forward` 里计算每实体几何摘要 `g_i`，加 `self.geom_nn` + **0 初始化的 gate** 到 token：
  `tok = entity_in(feat) + self.geom_gate * self.geom_nn(g_i)`（gate=0 时与 best_v11 数值等价 → `load_state_dict(best_v11, strict=False)` 可直接 warm-start）。
  - **静态支撑特征（重点）**：实体集合里 ground/斜坡/桌柜本身就是 static 实体（有 `S_HALF`、`quat`、`S_SHAPE`）。对每个 dynamic i，把 `p_i` 变到 static j 的局部坐标（`quat_to_matrix(quat_j)`，`integrator.py` 已有），clamp 到 `half_j`（**注意 `S_HALF` 存的是除以 `HALF_SCALE=16` 的归一化值，要乘回米**）得最近点 `c_ij`；`d=p_i−c_ij`，`dist`，`n=d/||d||`（支撑法线，世界系），`gap=dist−r_i`（`r_i` 可为 `||half_i||`，或按 shape 用支撑半径）；`r_c=c_ij−p_i`（力矩臂，3 维）；`g·n`（1）；`friction_j`；取 `gap` 最小/次小的 0–2 个支撑聚合：`[min_gap, n(3), r_c(3), r_c×n(3), g·n, friction, gap_soft_count]` ≈ 13–16 维。
  - **dyn-dyn 配对特征（次重点）**：Δp/距离/`gap≈dist−r_i−r_j`/Δv/mass ratio/friction；按 `softmin(gap)` 或 k=3 最近聚合：`[Σ w Δp̂, Σ w Δv, min_gap, count]` ≈ 10–14 维。
  - `g_i` 总计 ~28–32 维，`Linear(32→128)+GELU+Linear(128→128)` ≈ 21k 参数 + gate。全部 mask self / padding；`forward_window` 与 `rollout` 自动逐帧重算（rollout 中随 pos 变化）。
  - 可选：把 `dw` 从共享 `ff` 拆出独立小头（`self.ff_w = nn.Sequential(Linear(d,d), GELU())`），因为旋转在共享头里是附属项；成本极小。
- **P1b（若 P1a 有信号；真正的 pair message passing）**：新建 `vwmodel/models/pair_block.py`：`e_ij = MLP([h_i, h_j, g_ij])`，`a_ij = softmax_j(MLP_a(g_ij) + h_i·h_j/√d)`（带 mask），`h_i ← h_i + MLP([h_i, Σ_j a_ij e_ij])`；在 ISAB 第 2 层后插 1–2 个 block（可 weight-tied）。把 static 支撑也当节点（一个 static 可对多个 dynamic 广播），或把 static 边聚合成一个 support summary 作为输入。参数量 ~150–250k（1.69M→1.9–2.0M），forward O(N²·d)，N≤32 → 估计 +10–25%/step，显存多 <2 GB。
  - 注意：不要拆掉 ISAB 的 global token；所有 pair 用 `entity_mask`（padding 的 pos=0/half=0 实体不能参与）。如果担心 O(N²)，P1a 的特征已经能拿到大部分收益，P1b 只在 P1a 有 ≥5% 时上。

**成本**：P1a 参数 +~21–60k、步时 <5%；**对照 + P1a 各 600 步 ≈ 2×35–50 min**（串行）。P1b 另 +200k 参数、+15%/step，600–800 步 ≈ 50–70 min。显存无压力。

**预期指标（如果成立）**：P1a：h60 11.1 → 10.0–10.5（−5–10%），h120 24.3 → 21.5–23（−5–10%）；**pile / ramp / freefall 至少一个族 h60 下降 ≥10%**（pile 19.0、freefall 17.7 是最大头）；h120 旋转误差下降 10–20%；h6 ≤ +10%、h24 ≤ +5%（按同一协议对照；early-window 下约 0.30 / 2.7 cm）。P1b：在 P1a 基础上再 −3–8%。若全不成立，则 h60 变化在 ±2–3% 内、by_family 无一致方向。

**风险**：几何特征冗余（模型能从 pos 学一部分）、过拟合（数据 9 万集，风险中）、pair mask/半尺寸单位写错（**`S_HALF` 归一化必须 ×16**；ground 的 half 是 15 m 级，不能把它和 dyn 一样用质心距处理，必须用 point-to-OBB 的 gap，否则 gap 恒负）、P1b 的 O(N²) 性能。缓解：P1a gate=0 + 单测（构造已知地面/球体检查 gap/normal/力矩臂符号）；先只加 static 支撑特征看 by_family 是否按预测方向（pile/ramp/freefall 降）变化；不对就拆掉。

**最小验证实验与判据**
- 步骤 0（10 min，无训练）：用诊断的 `_scratch/diag_out/rollout_errors_start0.npz` 把误差按 `gap / normal / relative-speed / 是否仅 static 接触 / rot` 分桶，确认误差在几何上可预测（诊断已给“静态支撑 58%”这一半证据；再确认 `gap`/法线方向与误差相关，避免做无用特征）。
- 步骤 1（40–80 min）：warm-start best_v11；用修好的 loss（Huber+uniform+“α=0.75 尺度 + cap 8–16”或 lead 校准后的版本）；h_start≈6–16、h_end≈30–60 与对照一致；600 步、lr 3e-5、B16。**同时跑对照组（不加 geom）与 P1a 组**（同 seed/窗口/步数/超参）。在同一 216 (scene,window) 上算逐场景均值 + paired bootstrap。
- **Go 判据**：P1a 相对 control 的 h60 改善 ≥5% 且差值 paired 95% CI 不跨 0（或 h60/h120/h24 多数同向，h60 −5% 以上）；h6 退化 <10%；pile 或 ramp 或 freefall 的 h60 −10% 以上；collision/scatter/stack 不退化 >10%。**No-go**：h60 变化在 ±3% 内。Go → P1b；No-go → 停 P1，转 P2/P5。
- 最小日志：保存 per-scene per-h 误差与 bootstrap CI；checkpoint cfg 记录 `geom` 开关；P1a 若只让 pile 变好而别的族变差，要按 by_family 判断是否过拟合，谨慎。

### P2（第二优先，需先修 R3）：多尺度时间建模 —— stride 2/4 微调（+可选多视界 jump 头）

**核心假设**：长视界误差主要来自 60–120 次自回归的复合（step count 是误差放大器）。让一次 forward 推进 k=2/4 个物理帧（dt 由 `glob[G_DT]` 传），步数降到 30/15，在固定物理时间上降误差/提速。历史 stride 4 在旧验收上有效（h60 19.7→3.58，旧口径），但**从未在冻结基准和正确 stride 管道上被测过**；当前路径有 R3 的 bug，必须先修。

**改动范围 / 代码位置**
- 必做前置：修 `vwmodel/data/dataset.py::ShardDataset.sample` 的 stride 默认（R3）；补测试（`stride=2` 时帧号、`glob[G_DT]=2`、`_rescale_dt` 生效；stage2 的 `pos_scale` 与实际步长一致）；`gate/rollout/core_bench/counterfactual` 统一传 `ds.stride`。
- 基准改 `vwmodel/eval/core_bench.py`：`STRIDE` 从常量改成参数（`--stride` 或 `--horizon-frames`）；**所有 marks 用物理帧定义**：`calls = frames // stride`，`row[h_frames] = mpjpe at step calls`；`window_starts` 用 `max_start = tlen−1−horizon_frames`（而不是用 horizon 调用的旧写法）；stride=2 时 start 对齐偶数帧。
- 训练：`stage2 --stride 2 --h-start 4 --h-end 16 --steps 500 --lr 3e-5`（h 为调用数，即 8–32 帧），再从该 ckpt `--h-start 8 --h-end 30 --steps 400 --lr 2e-5`（16–60 帧）。`_rescale_dt` 已会乘 G_DT；`pos_scale = sigma_pos_inc*stride` 正确（只要 sample 真用 stride）。
- **P2b（可选，多视界直接预测）**：在 `WorldModel` 增加 `jump_head`，对 Δ∈{6,24,60} 帧直接回归 `pos_{t+Δ}−pos_t`（从当前 entity token 或 rollout 初始 token 出），辅助 loss 权重 0.1，仅在 teacher-forced 窗口（window≥60）上算。目的：不经过长 BPTT 给 trunk 长视界梯度；推理时可用 one-shot jump 对照/混合。成本：window=60 的 teacher-forced 前向每 batch 60 次 ≈ 一次 h60 rollout 的成本；600 步约 1.5–2.5h。**只在 P2a 成功后**做 1 小时附加试验。

**成本**：修 R3 + 基准改造 30–60 min（CPU 可做）；stride=2 微调 500+400 步（h 调用数 ≤16/≤30）约 30–60 min；benchmark 5–10 min。总 ≤2h。显存不变。

**预期指标**：若成立：固定物理时间 h60（stride 2：30 次调用）相对 stride 1 的 11.1 → **≤9.8（−12%）**，h120 ≤22（−10%）；单次调用延迟 ×2 改善；per-call 的 h6（3 calls = 6 帧）允许变差到 ≤0.6 cm。若 stride2 微调后 h60 仍在 10.5–11.5（与 baseline 持平/略差）→ no-go；stride4 仅作为 stride2 成立后的进一步对照（15 calls → h60）。

- **零样本探针（本报告已做，CPU，24 个 frozen 场景 start=0，h60 累计 MPJPE）**：stride1 = **30.35 cm**，stride2 = **42.17 cm**，stride4 = **65.50 cm**。→ 零样本直接换 stride 不行（模型没见过 G_DT>1 的分布），必须微调；如果微调后追不回 stride1 就 no-go。
- **风险**：① “固定物理时间”与“固定调用次数”口径必须改，否则旧 h6 门槛失效、stride 模型天生吃亏；若评测仍坚持 h6=6 次调用，需明确新门槛。② action 语义：action 按帧存，stride 采样只取每 k 帧的 action；数据里 action 多为常量段（持续 8–10 帧），风险较小但要核对。③ 步长增大后单步误差/混沌序列不同，可能“步数少但每步误差大”抵消。④ 与历史旧 stride=4 结果不可直接比较（数据/划分/评测全变了）；且 11-15 之前的 loop stride4 数字受 R3 污染。
- **最小验证**：修 R3 → zero-shot 探针（已做）→ 500 步 stride2 微调 → 在 72 场景 3 窗口（物理帧口径）上与 stride1 best_v11 比 h6/h24/h60/h120；**Go**：h60 固定帧改善 ≥8–10% 且 h24 不退化 >5%；**No-go**：改善 <3%。Go 后跑第二阶段到 120 帧并考虑 P2b。

### P3（第三，只在 P1 有信号后）：学习型成对冲量层（Newton 第三定律 / 质量归一）

**核心假设**：当前 dv 是逐实体独立回归；接触冲击本质是**成对**的（等大反向，按 1/m 分配）。让网络为每对 (i,j)（**包括 dynamic–static 支撑，因为 58% 误差在静态支撑**）预测接触冲量 `J_ij`（法向+切向），按 `Δv_i += J_ij/m_i`、`Δv_j −= J_ij/m_j` 施加（static 按无限质量处理），把“第三定律/动量守恒/质量缩放”结构性写进去；可叠 1–2 次迭代。期望接触密集族（pile/ramp/freefall）改善，并改善 N 泛化。
- 与 README 失败的 `contact_solver` 区别：那个是手工几何法线 + PGS + 硬求解，在真实堆叠数据发散（MSE 2775）；这里是**从数据学习的成对冲量**，gate 初始 0（从 base 等价起步），只做 1 次/少数次，法线/切向由特征学，不假定质心连线；且包含静态支撑。**不是**把原 solver 接回来。
- 改动：`vwmodel/models/pair_impulse.py`；`WorldModel.forward` 在 ISAB 后、dv 预测前：从 `e` + `g_ij`（P1 的几何）得每对权重/冲量，按 entity_mask / mass（`schema.mass_from_static` 的 torch 版：`expm1(clamp(s_log_mass,0,1)*log1p(20))`，注意 v1.1 static 索引）/ dynamic 施加；法向沿“到支撑最近点方向”（P1a 已算）而非质心连线。参数 ~150–400k；每步 +20–40%；N≤32 显存尚可。
- **成本**：600–800 步 fine-tune ≈ 50–70 min；动量残差诊断 10 min。
- **预期**：成立则 pile/ramp h60 −10–20%、collision −5–15%、h120 −5–15%；h6/h24 不变差；对 GT 接触对的动量残差 `|m_i Δv_i + m_j Δv_j|`（不含静态支撑 vs 含静态）明显下降。**No-go**：动量残差没改或 h60 无变化。
- **风险**：高（训练不稳定、与 `dv` 网络重复计力、门控塌缩到 0 或爆炸、O(N²) 成本）；属于第二层赌注。**只有 P1b 有 ≥5% gain 才值得启动**；否则停在 P1。
- **最小验证**：① 在 best_v11 rollout 上用 GT 接触标签 + GT Δv 算动量残差基线（确认模型确实不守恒；把 static 支撑当外冲量另计）；② 加 gate=0 的 pair impulse 层，warm-start best_v11，同 P1 的 600 步对照；**Go**：h60 −≥5% 且接触族 ≥2 个改善、动量残差 −≥30%；**No-go**：无变化/发散。

### P4（第四 / 低优先，需重训；零样本已否）：权重共享的迭代细化（latent refinement）

- **假设**：单次 4 层 ISAB 不足以解多接触；重复消息传递（权重共享迭代 2–3 次）能逼近“求解”，类似 learned PGS。
- **零样本 probe（本报告已做，CPU，24 场景 start=0，h60 累计）**：把 best_v11 的 4 个 ISAB 层权重共享重复 2/3 次（不改训练）——baseline 4 layers **30.35** → ×2 **69.30** → ×3 **97.02**（h24 8.99 → 26.80 / 30.72）。→ 现有权重对更深计算图完全 OOD，**不能免费迭代**；要做必须重训。
- 若做：weight-tied 2-iteration（共享最后的 pair block 或最后 2 个 ISAB）；600 步 fine-tune；+30–60% 步时。预期 h60 −3–5%（若成立）；风险中高。排在 P1/P2/P3 之后，**1–3h 预算里不优先**。

### P5（快速卫生项，可与 P1 并行做对照）：输入白化 / 动态归一化 / 支撑约束

- 内容（按性价比，**单变量**做）：
  - **(a) 输入白化（R9）**：pos/σ、lin/σ、ang/σ；action `asinh(F/20)` 或 `F/20` + `F/m·dt` 特征；static half 用米或 log-parameterization。预期 h60 1–5%，低风险。
  - **(b) 动态归一化（R10）**：pos/rot/lin/ang 的 `n_valid` 改成 dynamic-only；`entity_weight` 归一并保持总尺度。低风险。
  - **(c) 支撑约束（R11）**：用 P1a 的 point-to-OBB gap，把 `relu(-gap)^2` 作为 stage2 的 support-gap loss（比只对 z<floor 的 penetration 更贴合 ramp/table/pile）；同时做 5 min 的推理 `clip_floor=True` 消融。预期 freefall/pile h120 几 %。
  - **(d) 超参可审计**：`--action-scale` 等进 CLI；cfg 记录 loss/gamma/h/核；训练日志加 per-channel 加权贡献与梯度范数。
  - **(e) 短视界回炉**：若 P1/P2 用 h16→60 后 h6/h24 退化，阶段末 200–300 步 h4–16、lr 1.5e-5 回炉（训练课程，不是新模型）。
- **成本**：2 个 400–600 步对照 ≈ 40–80 min；必须单变量；否则无法归因。若只选一个，先 (b)+(a) 合为“输入/损失归一化”一项；再做 (c) 的推理消融（5 min）。

---

## 4. 优先级排序与“先做什么 / 不做什么”

### 4.1 建议顺序（单卡串行）

| 顺序 | 动作 | 预计收益 | 成本 | 前置/依赖 |
|---|---|---|---|---|
| **P0-1** | 完成 `lh_huber_v1`；按诊断 §4.4 校准 loss（α≈0.75、cap 8–16、horizon mixture / 短视界保护；按 teacher_prob 校通道） | 判定“长视界信号”是否瓶颈；h60 −≥0.5、h120 −≥0.8 | 运行中 + ≤2 个实验 | 无 |
| **P0-2** | 修 R3/R4/R5/R6/R7；定 `core_v3`（per-h 3 窗口 + 逐场景 + paired bootstrap）；重跑 best_v11 与新 baseline | 不涨点，但决定所有结论可信度 | 0.5–1h（CPU 为主） | 无 |
| **P1a** | 支撑/接触几何 summary（gate=0 warm-start，static 支撑优先） | h60 −5–10%、pile/ramp −10% | 40–80min（control+P1a） | P0-2；修好的 loss |
| **P1b** | PairBlock（static+dyn 边、注意力偏置），仅 P1a 通过后 | 再 −3–8% | +50–70min | P1a ≥5% |
| **P2** | 修 R3 → stride-2 微调（先 500 步→再 400 步）+ 固定物理帧基准确认 | h60 −8–12%（若成立） | ≤2h | R3；P0-2 |
| **P3** | 学习型成对冲量（含静态支撑反力） | pile/ramp −10–20% | 1–2h | P1 有信号 |
| **P4** | weight-tied 迭代细化 | 期望小 | 1–2h | 需重训，排最后 |
| **P5** | 输入白化/动态归一化/support-gap/clip_floor 消融 | 1–5% | 每个 40–80min | 可并行 CPU；单变量 |

### 4.2 现在（0–30 分钟）就做

1. 让 `lh_huber_v1` 跑完（13:00 时 180 步 @557s、h=23；1200 步 h→60，预计还需 1.5–2h）。**别中途按 step100 的 13.1 下结论**：uniform+sqrt 会牺牲短视界，且 h16→60 没有短项。若它最后 h60 降但 h6/h24 回退，按 §4.4 的 α=0.75 + cap8–16 + 短视界 mixture 再跑一次；若 h60 不降，最多再 1 个 loss 实验就转 P1。
2. 修 R3（stride 默认）、R4（counterfactual start=0）、R5（固定 val 窗口）、R6（per-h 基准 + paired bootstrap + 逐场景输出）、R7（contact F1 聚合）。这几个都是纯评测/数据管道修复，不改模型，CPU 即可。
3. 用当前 `core_bench.py` 重跑 `best_v11` 的 per-h 基线（本报告 §5.1 已给 CPU 版本）；把 README 的 11.4/26.4 标为旧口径、把 `bench_v2` 的 11.114 标为 early-window。
4. 准备 P1a：先写 `g_i` 特征 + 单测（ground/球/斜坡几何 sanity check），gate=0；等 GPU 空出来先跑 control、再 P1a。

### 4.3 不要做（no-go 清单）

- ❌ 不要再用 `runs/core_longhz.json` 的 12.5 与 README 的 11.4 比较；也不要把 `core_bench_latest` 的 11.354 当新基线。**“ft_longhz 更差”是同一权重 + 不同窗口协议**；长视界方向仍待 `lh_huber_v1` 正确检验。
- ❌ 不要在修 R3 前跑 `--stride != 1` 的任何训练/评测（会静默按 stride=1 训练、按 self.stride 验证）；**11-15 之前 `loop_train.py` 的 stride4 loop 结果作废**，不要再引用。
- ❌ 不要用 teacher-forced val loss 选模/早停；不要用 `evaluate` 的 15 步窗口代表 h60；不要用 `bench(horizon=120)` 的 h6/h24/h60 与其他 horizon 的 run 混比。
- ❌ 不重做已排除方向：capacity（wide_s1 h60 23.96 / wide_s2 h60 14.01，均未超过 11.1）、soup（16.39）、ensemble（−0.8%）、加数据/高密度数据（N 泛化 0.309→0.312）、提高 contact_weight（退 10%）、解析 action prior / 硬 F/m / 可学习 gate、手写 contact_solver（真实堆叠 MSE 2775 发散）、未修梯度的长视界微调。
- ❌ 不要在 P1a 无信号时直接做 P1b/P3/P4；不要同时改 P1+P2+P5（无法归因）；不要用单次 72 场景 <5% 差异下结论（未过 paired CI）；不要只看 h60 平均值而忽略 by_family / top-5 pile 集中度（诊断：5 个 pile 占 h120 误差 33%）。
- ❌ 不要把 action 相关收益当 core 收益：frozen 72 里 freefall/pile/ramp 完全无外力，只有 collision/scatter/stack 共 36/72 个 episode 有外力（最大 351 N）；core 的 6 个族里 freefall/pile 是误差最大头。

---

## 5. 基准与复现数据（本报告实测）

### 5.1 best_v11 在冻结 72 场景、3 窗口、按 horizon 各自的 h（CPU 复现，`_tmp/bench_all_h.py`）

| 视界 (帧/步) | all MPJPE (cm) | 逐场景 sd (cm) | SE (cm) | bootstrap 95% CI (cm) | collision | freefall | pile | ramp | scatter | stack |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| h6 | **0.377** | 0.279 | 0.033 | [0.316, 0.445] | 0.21 | 0.51 | 0.77 | 0.39 | 0.24 | 0.14 |
| h24 | **2.741** | 2.322 | 0.274 | [2.257, 3.298] | 1.31 | 3.50 | 6.83 | 2.19 | 1.80 | 0.82 |
| h60 | **10.598** | 7.683 | 0.905 | [8.904, 12.364] | 5.43 | 15.90 | 22.88 | 9.00 | 7.32 | 3.06 |
| h120 | **24.320** | 16.091 | 1.896 | [20.833, 28.112] | 13.02 | 33.75 | 47.00 | 24.82 | 17.41 | 9.92 |

（每格 = 72 场景 × 3 窗口；h 的窗口 = `window_starts(ds,i,h,3)` 的 [0, mid, max_start(h)]。h6/h24 在全窗口上比 early-window 的 0.268/2.490 高，因为后段帧运动更快；h120 因 max_start=7 与 early-window 相同，24.320 与 bench_v2 完全一致——交叉验证了脚本。）

> 读法：`h_cm` 与 `core_bench.bench` 一致（对 t=1..h 的所有步、所有 mask 实体、所有坐标求平均的 MPJPE）。`scene_sd_cm` 是 72 个“场景三个窗口平均”的逐场景 sd，`se_cm`/`ci95_cm` 是逐场景 bootstrap。**与 §0.2 的 `bench_v2` 对照**：h60 10.598 vs early-window 11.114，说明同一权重因窗口不同可差 ~0.5 cm，by_family 更大。**建议以此 per-h 表为新基线**（等 lead 决定）。
> `bench_v2`（early-window, horizon=120）by_family h60/h120：collision 6.358/13.021、freefall 17.671/33.750、pile 19.048/46.999、ramp 8.784/24.822、scatter 10.790/17.407、stack 4.035/9.919。

### 5.2 本报告其它实测数字（可复现）

- `best_v11 == ft_longhz`：SHA-256 前缀 `667E2344C694478A`，6,806,410 B；cfg：`d=128, layers=4, heads=8, inducing=32, window=60, gravity_prior=False, action_prior=False, action_scale=1.0, contact_friction=False`；参数量 1,691,912。
- 输入/数据：pos rms 1.87 m（p99 8.0）、lin rms 1.58 m/s、ang rms 10.0 rad/s（p99 34.3）、half 归一化 /16；action：acted 集稀疏（每集约 8–10 帧单实体受力），非零 p50 10–224 N、p99 最高 535 N、max 553 N；acted episode 占比因 family 而异（抽查 shard 0/10/110/130 为 0，30/50/150/170 为 1.0）。
- 接触（shards 0/40/90/140/180，64 eps × 7 frames，valid-only）：7.11 pairs/frame（dyn-dyn 1.51、dyn-static 5.18、static-static 0.41）；94.4% 帧有 ≥1 接触；平均 8.85 valid、6.94 dynamic。**未 mask 时曾看到 263 pairs/frame 全是 padded zero-half 体——接触 loss 已按 entity_mask 排除，不是 bug。**
- 冻结 72 场景：全部 tlen=128，6 族×12，n_ent 3–21（4:13、3:12、14:10、13:10、5:8、21:6 …）；36/72 个 episode 有 action（collision 12/12、scatter 12/12、stack 12/12；freefall/pile/ramp 0/12），max action 351.2 N。
- 零样本 stride 探针（24 frozen，每族 4，start=0，h60 累计）：stride1 30.35 → stride2 42.17 → stride4 65.50 cm。
- 零样本“权重共享迭代”探针（同上 24 场景 start=0）：4 layers 30.35 → ×2 69.30 → ×3 97.02 cm（h24 8.99→26.80/30.72）。
- loss 公式：pos cap 阈值 4·σ_inc=4.73 cm；rot 0.2 rad=11.5°；lin 5.34 m/s；ang 16.04 rad/s；γ=0.85 h=60 时前 30 步占 99.2%、后 30 步 0.76%；除以 `(b*h)` 后总尺度 ~0.11。
- `lh_huber_v1`（运行中）：60 步 190s → ~3.2 s/step（h=18）；到 180 步 557s（h=23）；val pos 0.0056–0.0070（量级已正常）。`bench_lh_v1_100.json`：h6 0.309 / h24 2.968 / h60 13.089 / h120 31.083（early-window 口径）→ 退化；与 lead 观察一致。
- 诊断报告（start=0, 120 步）：h6 0.298 / h24 2.922 / h60 12.020 / h120 27.281；动态-only 0.339/3.325/13.678/31.044；端点 h6 0.690/h24 7.132/h60 28.380/h120 55.782；误差增长 ~t^1.34（累计标记 ~h^1.52）。

### 5.3 关键代码位置

| 文件 | 位置/函数 | 内容 |
|---|---|---|
| `vwmodel/models/world_model.py` | `WorldModel.__init__`（in_dim 36、`ff`、`contact`、priors） / `forward`（feat 拼接、ISAB、dv/dw、contact_logit、gravity/action/friction） / `rollout`（teacher forcing、noise、clip_floor） | 无 pair 几何；dv/dw 共享 ff；contact head 不回灌 |
| `vwmodel/models/set_transformer.py` | `MAB` / `ISAB` | mask 正确；inducing m=32 瓶颈 |
| `vwmodel/models/integrator.py` | `integrate` / `quat_to_matrix` / `quat_to_rot6d` | 半隐式更新 + exp map；可复用 `quat_to_matrix` |
| `vwmodel/train/losses.py` | `dynamics_loss` / `contact_loss` / `penetration_loss` / `entity_weight_from_action` | clamp+gamma 默认；lead 已加 huber/uniform/sqrt 选项；sqrt 只作用 pos/rot |
| `vwmodel/train/engine.py` | `evaluate` / `train_stage1` | pos_scale 已传入 evaluate；val 窗口 RNG 问题仍在 |
| `vwmodel/train/stage2.py` | `train_rollout`（`tr.sample(...)` 未传 stride；evaluate online vs EMA） | R3、R8 |
| `vwmodel/data/dataset.py` | `ShardDataset.sample`（stride 默认 1）、`_rescale_dt` | R3 |
| `vwmodel/eval/core_bench.py` | `window_starts` / `bench` / `marks` | R6；hash 已修 |
| `vwmodel/eval/rollout.py` | `make_batches` / `rollout_metrics` contact_scores | R5、R7 |
| `vwmodel/eval/counterfactual.py` | `sample(ref_i,horizon)`、`sample(cf_i,horizon)` | R4 |
| `vwmodel/eval/gate.py` | `evaluate_all`（ds 复用、stride） | R5、R3 |
| `vwmodel/factory/contact_label.py` | `contact_batch_shaped` / `shapes_from_static` | 训练标签（注意 padding 对） |

---

## 6. 给 lead 的 3 句总结

1. **先修口径再做模型**：`best_v11 == ft_longhz`，12.5 与 11.4 的差别来自窗口协议而不是模型；把 per-h 3 窗口 + 逐场景 paired bootstrap 定为新规范，并修 stride/counterfactual/contact-F1/val 这几个评测 bug。当前 `lh_huber_v1` 的 13.1 是 uniform+√h 过激的预期产物；按 α≈0.75 + cap 8–16 + 短视界 mixture 校准，别据此否定长视界方向。
2. **最值得试的新架构是 P1：支撑/接触几何 + 关系感知消息传递**。诊断显示 58% 的 h120 误差来自“仅与静态支撑接触的运动体”，而模型现在连“到支撑面的 gap/法线/相对速度/力矩臂”都没有显式输入；P1a 只要 ~20–60k 新参数、gate=0 可等价 warm-start、40–80 min 可判。P1a 有 ≥5% 再上 P1b PairBlock 和 P3 成对冲量层。
3. **第二杠杆是 P2 stride-2/4 微调**（历史唯一把 h60 大幅降下去的时间因素），但必须先修 R3（当前 `sample` 默认 stride=1 会静默吞掉 `--stride`）并改成固定物理帧口径；零样本 stride2 会从 30.35 退化到 42.17，必须微调（≤2h 可验）。其余（capacity/soup/ensemble/加数据/contact 加权/硬解析力先验/手写 solver/纯迭代）不要再投入。
