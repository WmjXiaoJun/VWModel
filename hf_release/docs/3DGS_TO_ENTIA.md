# 从像素到 ENTIA：3DGS 到底能不能“绕过 JEPA”？

**短答：不能简单理解成“有图片 → 3DGS → ENTIA 就完全绕过 JEPA”。**
3DGS 是**场景重建/渲染表示**，JEPA 是**表征学习范式**；两者不在同一层面。
3DGS 可以成为像素输入的一条感知前端，但它**本身不给出 ENTIA 需要的物体状态和接触/物理参数**。
只有在补齐实例分割、位姿/速度估计、形状与物理参数、接触标签与动作这几步之后，
显式状态预测的 ENTIA 才可以不依赖一个 JEPA 潜空间来做动力学。以当前工程状态，**3DGS 还没有接入训练**。

## 1. 现在 ENTIA 的训练数据是什么

- 训练数据来自 MuJoCo 状态轨迹：`pos(3) / quat(4) / linvel(3) / angvel(3) / action(6)`、
  `static`（质量、摩擦、恢复系数、形状、半尺寸、类型）、`glob`（dt、重力等）、`contact` 几何标签。
- `data/shards_v11` 的 shard 数组里**没有 image / camera / depth / point / splat** 字段（已查）。
- 每个 episode 的 `backend` 是 `mujoco`（manifest 顶层的 `backend: blender` 是打包脚本写死的旧字段，
  不代表训练用了 Blender 或 3DGS；渲染只用于演示视频）。
- 仓库中没有任何 3DGS / Gaussian Splatting 代码或依赖。

所以：**现在确实没有用 3DGS 做训练，模型只吃结构化状态，不吃像素。**

## 2. 3DGS 能给你什么、给不了什么

**能给的**（需要好的多视角/时序重建）：

- 场景的外观 + 近似几何（每个 Gaussian 的 center、scale、rotation、opacity、SH 颜色）；
- 在静态场景里可做新视角渲染、深度/法线图、点云/表面采样；
- 作为像素观测的显式几何表示，可用于分割/跟踪/表面重建的前端。

**给不了的（ENTIA 需要的）**：

| ENTIA 需要的输入 | 3DGS 直接给吗？ | 还需要什么 |
|---|---|---|
| 每实体的 `pos / quat` | 否 | 实例分割 + 跨帧追踪 + 刚体配准（如 OBB/物体坐标系拟合） |
| `linvel / angvel` | 否 | 时序重建后做一致的位姿求导、平滑/卡尔曼滤波 |
| 半尺寸/形状 | 近似 | 用 3DGS 几何拟合 box/sphere/cylinder/capsule；遮挡处要补全 |
| 质量、摩擦、恢复系数、阻尼 | **否** | 从交互/施力实验估计，或人工先验/场景元数据；像素本身不决定质量 |
| 接触标签 | 否 | 从重建的几何计算（当前 ENTIA 用 MuJoCo/OBB 几何标注），需要验证接触定义一致性 |
| action（力/力矩） | 否 | 需要控制器日志/动作元数据，或从观测反推，但反推有歧义 |
| 长时序轨迹 | 否 | 4DGS/ deformable 3DGS、逐帧重建或跟踪，否则会时间闪烁/漂移 |

另外，3DGS 的 photometric loss 只保证“渲染像原图”，**不保证几何/物理正确**：
镜面、透明、遮挡、薄物体、动态模糊都可能产生错误几何；3DGS 里也没有“接触力”概念。

## 3. 如果真要做“像素 → 3DGS → ENTIA”，正确流程图

```text
多视角/单目视频 + 相机位姿
      ↓
3DGS / 4DGS 重建（静态 3DGS + 逐帧或 deformable）
      ↓
实例分割 + 追踪（objects tracklets）
      ↓
逐帧 rigid/articulated 拟合 → pos, quat, half_extents, shape
      ↓
时序滤波 → linvel, angvel；几何接触 → contact labels
      ↓
物理参数估计/先验（mass, friction, restitution, damping）
      + action 日志
      ↓
拟合/校准后的 ENTIA 状态预测（可在估计轨迹上训练/微调）
      ↓
验证：held-out 物理状态误差（不是 PSNR）
```

这里 **3DGS 只是前端的几何/外观重建**；后面还需要一套“state estimation + physics identification”的栈。
如果这些步骤都准确，那么当然可以不用 JEPA 的 latent 预测来做动力学——因为你有显式状态真值/估计值。
但注意：
- 估计误差会进入 ENTIA 输入；当前模型对分布外状态、长视界误差很敏感；
- 接触/质量等监督会从“真值”变成“估计值”，需要重新验证误差与不确定性；
- 3DGS 本身不是 JEPA 的“替代品”，只是观测建模工具。JEPA 完全可以在感知阶段用于
  物体 token/几何表征的学习；ENTIA 负责显式状态动力学。

## 4. 可以绕开 JEPA 的条件

- 你能稳定拿到**物体级显式状态**（位置/旋转/速度/形状）与**物理属性**；
- 能拿到或可信估计 action；
- 能定义与训练一致的接触/碰撞标签；
- 能接受当前 1–2 秒误差（h60≈11 cm、h120≈23 cm，冻结基准；审计更差）与 OOD 边界。

如果这些条件不满足，那么“3DGS → ENTIA”依然会在感知/参数识别处卡住；这时 JEPA/自监督表征学习
可能正是解决“从像素学可迁移物体表征”的工具，而不是应被绕过的对象。

## 5. 现在是否用 3DGS 训练？

**没有。** 当前最佳 `ENTIA-3s2`（`runs/loop/best_v12/ckpt_final.pt`）只用 MuJoCo 状态轨迹训练。
3DGS 接入会是一个新的感知项目（还需相机、实例掩码、跟踪、参数估计与接触标注），不是当前模型的
一个轻量改动；本工程目前也不包含 3DGS 渲染/训练依赖。
