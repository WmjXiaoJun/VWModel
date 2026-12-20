# ENTIA 模型验证报告

> 结论先行：**没有“对任意场景都正确”的神经网络世界模型；不能证明这种意义下的‘完全正确’。**
> 本报告把“正确”拆成可验证的三层：硬契约（必须全部通过）、独立留出集上的统计精度（带置信区间）、
> 明确列出的分布外失效边界。下面所有数字都从当前 checkpoint 和本地数据重新算出。

- 日期：2026-12-19
- Checkpoint：`runs/loop/best_v12/ckpt_final.pt`
- SHA-256：`9abc42ec6523021ed1f945133a222dc09efb33a93de439f11ba5fd9795b9683b`
- 参数：1,691,911
- 硬契约：**14/14 PASS**

## 1. 硬契约（逐项通过/失败）

| 检查 | 结果 | 说明 |
|---|---|---|
| checkpoint_contract | **PASS** | d=128 layers=4 static_dim=15 params=1691911 stride=2 |
| frozen_split_is_held_out | **PASS** | n=72, all val bucket 90-94 (train is 0-89): True |
| rollout_shapes_finite | **PASS** | shape=(8, 15, 32, 3) finite=True |
| unit_quaternions | **PASS** | max |norm-1| = 1.19e-07 |
| static_bodies_locked | **PASS** | pos=0.0e+00 quat=0.0e+00 linvel=0.0e+00 |
| rollout_deterministic | **PASS** | exact bitwise equality on repeated call |
| teacher_forcing_equivalence | **PASS** | max pos diff 1.19e-07 |
| masked_slots_do_not_leak | **PASS** | max diff on valid entities after corrupting masked padding 0.00e+00 |
| permutation_equivariance | **PASS** | max diff after unpermute 2.68e-07 |
| free_rollout_future_state_independence | **PASS** | max diff after corrupting future states 0.00e+00 |
| action_changes_prediction | **PASS** | episode=41 max action=351.2 N, max pos diff=1.0077 m |
| fast_reader_matches_npz | **PASS** | 5 arrays compared on freefall:15055932 |
| metric_manual_equivalence | **PASS** | mpjpe_m=0.00775212 manual=0.00775212 |
| benchmark_reproducible_from_frozen_json | **PASS** | all 72 per-episode values match stored JSON: True |

## 2. 冻结基准的统计精度

72 个冻结场景（全部在 val 划分，且不在 train 划分） × 3 个固定窗口，horizon=120 early-window，model_stride=2、metric_stride=2：

| h6 | h24 | h60 | h120 |
|---:|---:|---:|---:|
| 0.345 cm | 2.481 cm | 10.636 cm | 22.968 cm |

h60 的 72 场景 bootstrap 95% CI：**[8.999, 12.411] cm**。

分族 h60 / h120：

| 族 | h60 | h120 |
|---|---:|---:|
| collision | 6.733 | 14.076 |
| freefall | 16.536 | 31.786 |
| pile | 17.527 | 45.699 |
| ramp | 8.401 | 20.545 |
| scatter | 11.38 | 18.144 |
| stack | 3.241 | 7.556 |

## 4. 分布外（OOD）边界探针（不是通过/失败门禁）

- 探针：single box free-fall in open space for 1 s (only 2 entities; outside the 10-30-object training distribution)
- 从 z=5.0 m 下落 1 s：预测 z=0.102 m（下降 4.898 m），解析自由落体 z=0.095 m（下降 4.905 m）
- 从 z=20.0 m 下落 1 s：预测 z=14.911 m（下降 5.089 m），解析自由落体 z=15.095 m（下降 4.905 m）
- 结论：These finite probes do not establish OOD correctness; the model is only validated inside the training distribution.

### 适用范围（必须同时写进使用说明）

- 只在训练分布内（10–30 个物体、常见场景族、60 Hz、训练动作范围）做 rollout 预测；
- 不能当通用物理引擎；少数合成探针通过 ≠ OOD 正确，极端推力/速度/未见形状未经验证；
- 2 秒误差会因接触序列混沌而快速增长：本 checkpoint 冻结基准 h60=10.636 cm、h120=22.968 cm，不能用于高精度绝对落点，只适合短视界/相对分支排序。

## 5. 如何复现

```powershell
$env:PYTHONPATH = (Get-Location).Path
.venv\Scripts\python.exe tools\verify_model.py --ckpt runs/loop/best_v12/ckpt_final.pt --stride 2 --no-audit
```

同时运行：`.venv\Scripts\python.exe -m pytest -q`（29 项单元测试）。
