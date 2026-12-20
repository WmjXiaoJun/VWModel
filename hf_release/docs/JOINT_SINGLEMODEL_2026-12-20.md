# 单模型联合训练（v11 + 高权重 class）— 2026-12-20

目标：不靠路由/adapter 两个模型，训练**一个 checkpoint** 同时覆盖通用和 class。

## 1. 先试 task arithmetic（权重插值）

`W(α)=W_best_v12+α·(W_class−W_best_v12)`（spec=class_stageB，lora=class_lora merged），frozen h60 / class heldout h60：

| α | spec：frozen / class | lora：frozen / class |
|---:|---|---|
| 0 | 9.881 / 10.711 | 9.881 / 10.711 |
| 0.1 | 9.999 / 10.266 | 9.983 / 10.279 |
| 0.2 | 10.238 / 9.841 | 10.201 / 9.903 |
| 0.3 | 10.565 / 9.445 | 10.513 / 9.592 |
| 0.5 | 11.426 / 8.829 | 11.380 / 9.163 |
| 1.0 | 14.807 / 8.546 | 14.625 / 9.102 |

→ 插值只是 tradeoff，**没有 α 能同时接近 9.88 / 8.5**。需要真正联合微调。

## 2. 单模型联合微调（本轮的答案）

数据：`shards_mixclass` = v11×1 + class×50（class 40%，157,384 集）；
`shards_mixclass20` = v11×1 + class×20（class 21%，119,674 集）。
从 `best_v12` 起，**固定最终课程 h30 / p=.15**、lr5e-6、150 步、batch16、stride2、contact .35。

| 模型 | frozen h60 | 冻结 h120 | v12 heldout | class heldout | 说明 |
|---|---:|---:|---:|---:|---|
| best_v12（基线） | **9.881** | **22.968** | **16.643** | 10.711 | 通用最佳 |
| **joint_class_v11_s2**（class×20） | **9.989** (+1.10%) | 23.227 (+1.13%) | 16.734 (+0.55%) | **9.102（−15.0%）** | **推荐单模型** |
| joint_class_v11_s1（class×50） | 10.094 (+2.15%) | — | 16.869 (+1.36%) | **9.050（−15.5%）** | 更偏 class |
| class-specialist（参考） | 14.807 | — | 19.721 | 8.546 | 通用崩 |
| class-LoRA（on，参考） | 14.625 | — | 19.816 | 9.102 | base 被完全覆盖 |
| RoutedWorldModel（参考） | 9.881 | 22.968 | 16.643 | 8.485 | 两个模型 |

- s2 的 frozen h60 +1.10%，配对 95% CI **[−0.37%, +2.55%]**（31 胜 41 负），点估计略差但不显著；
  h120 +1.13%。它**不是新的通用最佳**，但是**一个真正的单模型**：v11 通用 + class 都来自同一个 checkpoint，
  不再需要 router / adapter / 两张表。
- 也就是说：**能训练到一个模型下，代价是通用指标约 +1% 的折中**；若追求最强通用仍用 best_v12，
  若坚持单模型优先用 `runs/joint_class_v11_s2/ckpt_final.pt`。
- s2 的 class 结果与 class-LoRA 持平（9.102），且通用表现远好于 LoRA 的 merged 模型（9.989 vs14.625）。

## 3. 产物

- 单模型：`runs/joint_class_v11_s2/ckpt_final.pt`（推荐）；更偏 class：`runs/joint_class_v11_s1/ckpt_final.pt`
- 数据：`data/shards_mixclass20`、`data/shards_mixclass`（本地 hardlink；不占重复空间）
- 评测：`bench_fast_joint_class_v11_s2_h60.json` / `_h120.json`、`compare_joint_class_v11_s2_h60.json`、
  `bench_heldout_joint_class_v11_s2_class.json` / `_v12.json`
- 插值：`runs/interp/`、`runs/interp_eval.json`

## 4. 结论

单模型可以做到：class heldout 10.711→**9.102**（−15.0%），通用 9.881→9.989（+1.1%，CI 含0）。
不建议把 s2 说成“新通用最佳”；它是一个**通用+class 的均衡单模型**。如果要继续压缩这个 tradeoff，
可再在 s2 上用 v11 做短回放（但要监控 class 回落）。
