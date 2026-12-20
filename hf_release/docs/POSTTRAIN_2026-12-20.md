# 续训/微调/模型平均 2026-12-20（全部未超过 best_v12）

起点一律 `runs/loop/best_v12/ckpt_final.pt`（frozen h60 **9.881**）。
本轮所有实验的都是 **stride2 matched 网格**，除非另注。

## 1. 固定最终课程续训：课程重置是漂移主因

之前从 best 续训用 `h8→30, teacher .85→.15`（重置课程），lr2e-5/300 步 → h60 10.138（+2.6%），
lr5e-6/150 步 → 10.120（+2.4%）。
本轮按 **best_v12 结束时的课程固定 h30 / p=.15** 做 100 步、lr5e-6，只用 v11：

| 实验 | frozen h60 | 变化 | 备注 |
|---|---:|---:|---|
| `post_v11_h30_s1` | 9.956 | +0.76% | 仅 100 步；课程重置不是唯一原因，但小得多 |

→ 固定 h30 能把续训漂移压到 <1%，但**没有带来提升**。

## 2. 固定 h30 续训 × 新数据

| 实验 | frozen h60 | v12 heldout | class heldout | 结论 |
|---|---:|---:|---:|---|
| `post_mix1_h30_s1`（mix1 100步 lr5e-6） | 10.046 (+1.67%) | 16.967 (+1.95%) | 10.432 (−2.6%) | NO-GO |
| `post_v12_h30_s1`（只 v12，100步 lr1e-5） | 10.666 | 17.785 (+6.9%) | 10.399 | NO-GO |
| best_v12 基线 | **9.881** | **16.643** | 10.711 | — |

v12 专项微调反而把 v12 heldout 从 16.64 推到 17.79：新轴数据在现有目标/容量下不是可学增量，
继续加长/换 LR 没有出现改善。

## 3. Weight soup（best_v12 与续训模型的权重平均）

`runs/soups/`；h60 为 frozen，h120 为 1 窗口 early 口径。

| soup | frozen h60 | h120 early | v12 heldout | class heldout |
|---|---:|---:|---:|---:|
| best_v12 | 9.881 | 22.968 | 16.643 | 10.711 |
| best×.75 + post_v11_h30×.25 | **9.854** | **22.872** | 16.632 | 10.791 |
| best×.75 + post_mix1_h30×.25 | 9.876 | — | — | — |
| best×.5 + post_v11_h30×.5 | 9.861 | — | — | — |
| best×.5 + post_mix1_h30×.5 | 9.902 | — | — | — |

- soup v11 λ.25：h60 **−0.27%**，配对 CI **[−0.54%, +0.01%]**（49 胜 23 负），h120 −0.4%；
  是微小正向信号，但 **CI 跨 0，不显著**；class heldout 略差。**不升级为 best**。

## 4. 多模型 ensemble（每步平均 dv/dw 后积分）

`tools/bench_ensemble.py`；单模型回放已与 bench_fast 校验：best_v12 单模型 = 9.881。

| ensemble | frozen h60 |
|---|---:|
| best_v12 alone | 9.881 |
| best_v12 + p5_acted4_stageB | 9.857 |
| best_v12 + soup_v11_25 | 9.863 |
| best_v12 + p5_acted4_stageB + soup_v11_25 | **9.849** (−0.32%) |
| best_v12 + mix1_stageB | 9.917 |

→ 最多只省 0.03 cm（0.32%），且没有做逐集 CI；**不当作新 best**，只作为候选推理选项记录。

## 5. 结论与状态

- **best 仍是 `runs/loop/best_v12/ckpt_final.pt`**（frozen h60 9.881 / h120 22.968；v12 heldout 16.643；
  class heldout 10.711；class 路由 8.485）。
- 本轮新增：固定 h30 课程是控漂移的更好续训方式（+0.76% vs +2.4%），但续训仍没有净收益。
- soup / ensemble 只到 0.3% 级别，不显著；v12-specialist 失败。
- 若要继续真正提升通用模型，下一步应换**训练目标/结构/容量**（或从 stage1 重新预训练），
  而不是从 best 再多训几步。class/specialist 分支维持现状。

产物：`runs/post_v11_h30_s1`（9.956）、`runs/post_mix1_h30_s1`（10.046）、
`runs/post_v12_h30_s1`（10.666）、`runs/soups/*`、`runs/bench_soup*`、`runs/bench_ensemble_*`。
