# 真实 heldout 评估 & class-specialist（2026-12-20）

## 0. 先纠正之前一个口径问题

之前 `bench_fast_class_ood_slices.json` / `bench_fast_v12_ood_slices.json` 的切片（32 class 集、
84 v12 集）**没有按 ShardDataset 的 split 过滤**。对 `best_v12`（从没训过 class/v12）是未见数据，
但对 `mix1` 模型而言，这些切片里约 90% 是 train（`crc32(family:seed)%100 < 90`）→ 不能叫 OOD，
只是 in-distribution / 训练拟合。

**本报告统一用真正的 heldout**：`crc32(family:seed)%100 >= 90`（val+test；不参与梯度）。
- `v12` heldout：每轴最多 12 集 → **168 集**（v12 总 test+val 975）
- `class` heldout：每类每 mode 最多 8 集 → **111 集**（class 总 val+test 131）
- 评测协议不变：1 window，h60，stride2 matched 网格。
- 复现：`tools/bench_ood_slices.py CKPT --kinds v12,class --heldout --per-axis 12 --per-mode 8 --out-prefix runs/bench_heldout_<name>`

## 1. 主结果（heldout）

| 模型 | 旧冻结 h60 | v12 heldout h60 | class heldout h60 |
|---|---:|---:|---:|
| **best_v12**（当前通用最佳） | **9.881** | **16.643** | 10.711 |
| mix1 stageB（stageA 原版） | 10.119 | 17.004 (+2.2%) | 10.214 (−4.6%) |
| mix1 stageA | 10.562 | 17.278 (+3.8%) | 9.451 (−11.8%) |
| mix1 stageA→stageB | 10.199 | 16.941 (+1.8%) | 9.804 (−8.5%) |
| **class-specialist stageB** | 14.807 | 19.721 | **8.546 (−20.2%)** |

→ 修正后：**class 泛化改善是真的，但幅度从之前（非heldout）的 −21.8% 缩到 −11.8%（mix1 stageA）；
v12 轴在 heldout 上是 +1.8~+3.8% 变差，不是显著崩，但仍没学会。**
**`best_v12` 仍是通用最佳**；MIX1 全部 no-go 的结论不变。

## 2. class-specialist（`runs/class_stageB/ckpt_final.pt`）

从 class 表现最好的 `mix1_stageA` 继续，**只用 `shards_class_v1`** 跑 stageB：
250 步，h8→30，lr 1.5e-5，gamma .98，p .85→.15，batch16，stride2，contact .35（248 s）。
这是 class 专用分支，不是通用模型。

### 逐 class heldout h60（cm，111 集）

| class | best_v12 | mix1 stageA | class-specialist |
|---|---:|---:|---:|
| basketball | 16.935 | 16.575 | **17.241** ← 没改善 |
| soccer_ball | 21.051 | 21.483 | **21.190** ← 没改善 |
| book | 9.004 | 6.732 | **5.020** |
| brick | 6.961 | 6.283 | **4.643** |
| glass_cup_large | 7.535 | 5.734 | **4.738** |
| glass_cup_medium | 7.923 | 6.133 | **5.251** |
| glass_cup_small | 9.634 | 6.913 | **3.773** |
| plastic_cup | 6.089 | 5.290 | **5.522** |
| **总体** | 10.711 | 9.451 | **8.546** |

- 总体 **−20.2% vs best_v12**、−9.6% vs mix1_stageA；但**足球/篮球基本不动**（~21/17 cm），
  所以“效果”主要来自玻璃杯（small 9.63→3.77）、书、砖。
- 旧冻结集 9.881→14.807（严重退化）；v12 heldout 16.643→19.721。**不能当通用最佳**，
  只适合做 class demo / class 专用路由。
- 若要同时保留通用能力：需要 adapter/分域 head、按 class 路由，或用 replay/低 LR 方式再融合。

## 3. 现在可以说“有效果”的部分

- **class 专用模型有效果**：heldout class 上 8 个类总体 h60 8.55 vs 10.71，20.2% 改善；
  玻璃杯三个尺寸甚至 7.5–9.6 → 3.8–5.3。数字是真正的未见 heldout，不是训练集。
- **通用 ENTIA 还没突破 best_v12**（9.88）；gravity/friction 等 v12 轴仍未学会；通用模型不换。

产物：`runs/bench_heldout_*` 系列；`runs/bench_fast_class_stageB_h60_final.json`；
`runs/class_stageB/`（checkpoint 本地 big file，未进 git）；`runs/bench_heldout_class_stageB_*.json`。
