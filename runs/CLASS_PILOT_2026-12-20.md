# Class-conditioned MuJoCo pilot — data/shards_class_v1（2026-12-20）

首个从 `configs/physics_priors.json` 采样的 class→MuJoCo 数据；schema 仍是 1.1（36 维/实体），
**class/material 只放 meta sidecar**，暂不改模型输入。

## 1. 结果

- 生成器：`vwmodel/factory/class_scenes.py` + `tools/gen_class_pilot.py`
- **1,320 请求 → 1,257 accepted（95.2%）**，63 QA 拒绝，9.5 s（8 进程）
- 3 shards：`data/shards_class_v1/`（raw：`data/raw_class_v1/`）；seed 300,000,000–300,001,319
  **与 v11、v12 零交集**
- 8 个 object class：basketball 200、soccer_ball 200、glass_cup_large 159、glass_cup_medium 157、
  glass_cup_small 154、plastic_cup 153、book 135、brick 99
- 模式：drop 660、slide 597；面：9 个 surface（5 floor + 4 table）× 8 classes
- 无 NaN/Inf；quat 归一；`n_ent` 2–3
- manifest 带字段：`class_name` / `surface_name` / `surface_material` / `mode` / `drop_height` /
  `prior_version` / `breakable=False` / `class_scene=True`
- 采样统计（dynamic 实体）：basketball mass 0.57–0.65、μ 0.41–0.90、e 0.05–0.81；
  soccer mass 0.41–0.45、e 0.05–0.84；glass_cup_medium mass 0.16–0.42、μ 0.15–0.55、e 0.19–0.52；
  brick mass 2.01–2.69。范围对应 priors（含 carpet/grass 的低 e 档）。
- `drop` 高度按类自定义：basketball 0.8–1.8m、soccer 0.8–2.0m，玻璃杯/书/砖保持低能量（≤0.35m），
  明确是**不可碎刚性近似**，不是玻璃破碎真值。

## 2. 场景构造

- **floor 面**：1 个 static ground（15×15×0.05 m，friction 0）；1 个 dynamic object。
- **table 面**：ground + 1 个 static tabletop（half 从 priors 采样，top_height 0.7–0.78m，
  friction 0）+ dynamic object。**加了 ground 在桌下**，这样被推下桌的物体有真实落地，不被 QA
  误判成 ground_penetration（之前 smoke 8 个 rejection 因此修掉）。
- **drop**：物体在支撑面上方 `drop_height` 释放，随机 yaw。
- **slide**：物体放在支撑面，随机水平方向 force 作用 8–25 帧（accel 3–18 m/s²，按 class 分档）。
- pair friction 写入 dynamic 的 friction（因 ground/support friction=0 + MuJoCo 逐项 max，有效 μ=物体值）；
  restitution 从 `restitution.by_surface[surface.material]` 采样；damping=0（仍是死通道）。
- 类名、材质、mode、drop_height 只写 meta；ENTIA 输入维度不变。

## 3. 当前 `best_v12` 在 class pilot 的初始 OOD 基线

`runs/bench_fast_class_ood_slices.json`（每个 class 2 drop + 2 slide = 4 集，1 窗口，h60，stride2 matched）：

> 注：这里 32 集切片未按 heldout bucket 过滤；`best_v12` 从未训练 class，所以仍属未见数据，
> 但数值受切片选取影响。**统一 heldout 口径（crc32>=90，111 集）= 10.711**，见
> `runs/HELDOUT_AUDIT_2026-12-20.md`；class-specialist 达到 8.546。

- 总体 h60 = **12.79 cm**（旧冻结 9.88）；h6 .562、h24 3.098
- 逐 class h60：soccer_ball **27.71**、basketball **20.21**、glass_cup_medium 10.97、glass_cup_large 10.10、
  plastic_cup 9.14、glass_cup_small 8.78、book 8.45、brick 6.95
- → 球类（尤其 soccer）是 class 场景的主要难点；玻璃杯/书/砖接近或好于旧冻结。
  **样本量很小（4/class）的探针，不是正式 eval。**

## 4. 复现

```powershell
$env:PYTHONPATH=$PWD.Path; $env:VWMODEL_SCHEMA='1.1'
.\.venv\Scripts\python.exe tools\gen_class_pilot.py --out data/raw_class_v1 --per-combo 20 --workers 8
.\.venv\Scripts\python.exe -c "from vwmodel.data.shards import pack; pack('data/raw_class_v1','data/shards_class_v1',shard_size=512)"
```

## 5. 限制 / 下一步

- **class 没有进 schema**（只作 sidecar）；若要让 ENTIA 真正条件在 class 上，需扩 static / 加 embedding 并重训。
- 没有新形状：`sphere` 代表篮球/足球，`cylinder` 代表玻璃杯/塑料杯，`box` 代表书/砖，桌子/地面都是 box。
  空心杯/球的惯量、玻璃破碎、材质视觉外观都不在当前状态语义内。
- priors 是 DRAFT：官方球类的 mass/尺寸/e 较可信；玻璃/桌面/地面的 μ、e 多为低置信占位。
  **QA 95% 只说明生成有效，不代表先验准确。**
- 下一轮：① 把 v11 + v12 + class pilot 混合训练，看 class OOD 是否下降；
  ② 用真值参数做「class-prior vs GT static」的 ENTIA 对照（E6）；③ 加 multi-object class scenes / 新形状（schema 1.2）。
