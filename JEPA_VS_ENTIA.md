# ENTIA 是不是 JEPA？——概念对齐与边界说明

**短答：不是。** ENTIA 是一个 **entity-native 的显式状态空间动力学模型（neural simulator）**，
不是 JEPA（Joint Embedding Predictive Architecture）。两者都属于“预测式世界模型”这个大家族，
但训练目标和预测空间不同，不能因为都用了 Transformer / 都有 latent token 就混为一谈。

## 1. 逐项对比

| 维度 | JEPA（LeCun 等） | 当前 ENTIA |
|---|---|---|
| 预测目标 | **目标表征** `s_target = enc_target(x_{t+1})`，在 embedding space 里做预测 | **显式物理状态**：`pos`、`quat`、`linvel`、`angvel`，以及接触 logit |
| 损失 | 表征空间的距离（MSE/cosine 等），常配合 masking / EMA target encoder / stop-grad / 防坍缩正则 | 状态空间的 MPJPE、旋转测地角、线/角速度误差、接触 BCE、action 项等 |
| 生成式 vs 非生成式 | 非生成式：不重建像素；只预测抽象表征 | 不是像素生成模型，但**重建/回归的是物理状态**，不是“只预测 latent” |
| 输出怎么用 | 表征用于分类、检索、规划等下游；需要 probe 才能读出物理量 | 直接输出可物理解释的状态和接触，可接解析积分器、渲染、规划 |
| 编码器/目标网络 | 通常 context encoder + target encoder（EMA 或 stop-grad），学表征 | 单个 `WorldModel`：Set Transformer 编码实体集合 → 动力学头；没有独立 target encoder/EMA 目标 |
| 训练信号 | 自监督（预测被遮住的图像/视频 patch 的表征） | 有 MuJoCo 真值状态和几何接触标签的**监督学习** |
| 时间推进 | 通常在 latent 空间预测一步/多步（V-JEPA 等） | 显式半隐式积分：`v←v+dv, p←p+v·dt+…`，四元数 exp map；`glob[G_DT]` 控制 stride |

一句话：**ENTIA 的“表征”是中间 token，不是训练目标；它训练的是“下一帧物体状态对不对”，不是“下一帧的抽象表征像不像”。**

## 2. 如果硬要说相似之处

- 都是“预测未来 / 预测缺失信息”的世界模型，而不是生成像素的扩散模型；
- 都鼓励用紧凑的、对象级的表示，避免对无关像素细节建模；
- Set Transformer 的实体 token 可以看作物体的 latent 表示，接触头可以看作关系预测；
- 以后可以把“表征学习”作为辅助目标（例如未来 token 的 EMA 目标预测）叠在显式状态损失旁边。

这些相似性不等于架构定义相同。当前 ENTIA 没有：
- EMA / stop-grad 的目标编码器；
- 在 latent space 里计算的主损失；
- masking 预训练 / 多视图表征目标；
- probe 评测协议或防表征坍缩项。

## 3. 如果要改成 JEPA 风格，具体差什么

```text
current:   s_t --enc--> z_t --predictor--> (dv, dw, contact) --> integrate --> s_{t+1}
           loss: |s_{t+1} - s_gt|  (state space)

JEPA-ish:  s_t --enc--> z_t --predictor--> z_hat_{t+1}
                         s_{t+1} --enc_target(EMA, stop-grad)--> z_target
           loss: |z_hat - z_target|  (+ anti-collapse regularizer)
           decode/eval: probe(z_t) -> state
```

需要注意：

1. **JEPA 的主损失不约束显式状态**。要拿来做仿真/控制，仍然需要 probe 或解码头把 latent 读回 `pos/quat/vel`，否则无法比较 MuJoCo 真值、无法做碰撞/接触的几何约束。
2. JEPA 的卖点常是“无标签/少标签、表征可迁移”；我们这里有 9.4 万集带 MuJoCo 真值的状态轨迹，显式监督本身信息量很大，直接换 JEPA 可能把已有的物理监督丢掉。
3. 更现实的方向是 **混合**：保持显式状态损失 + 解析积分器，额外加一个“预测下一步实体 token 的 EMA/stop-grad 目标”作为辅助表征正则；先做消融，不要一上来重写主干。
4. 目前的主要瓶颈（长视界误差平台、接触/支撑运动）是 **物理建模和训练信号** 问题；没有证据表明换成 JEPA 会直接解决它。

## 4. 结论

- **现在做的不是 JEPA**；准确说是：**实体集显式状态预测器 + 解析刚体积分器 + 接触辅助头的 world model / neural physics engine**。
- 可以借鉴 JEPA 的表征目标/EMA teacher，但应在显式状态主任务上做“辅助项”，而不是把整个模型改名为 JEPA。
- 评测时也要按这个定位：验证的是“在训练分布内的显式物理状态预测精度”，不是“通用视觉/物理表征已对齐”。

## 5. 那 ENTIA 是不是没有 JEPA 的“表征塌陷”缺点？是不是更强？

### 5.1 塌陷风险

- **标准意义上的 joint-embedding collapse 在 ENTIA 里结构上基本不存在。**
  JEPA 的主损失是 `||pred(enc(x)) - enc_target(y)||`；如果 encoder 把所有输入映到同一个常量，损失可以为 0。
  因此 JEPA 需要 EMA target / stop-grad / 多视图或防坍缩正则来避免退化解。
  ENTIA 的主损失直接约束 `pos / quat / linvel / angvel / contact` 对 MuJoCo 真值的误差；
  encoder 输出恒定会导致输出恒定，直接产生巨大状态误差，**没有“所有实体表征相同即零损失”的捷径**。
  解析积分器、静态体锁定和物理状态通道也各自提供了锚点。
- 但“没有 JEPA 式塌陷”不等于没有退化：
  - 模型仍可能忽略部分输入（例如不看 action、忽略少数实体），我们的 `action_changes_prediction` / 实体等变检查能发现一部分；
  - 可能过拟合训练分布、在 OOD/长视界发散（实测 h120 约 23–32 cm）；
  - 可能出现 mode averaging、接触误判、少数族回退（stride2 上 collision/scatter/table 仍会变差）。
  这些属于**监督拟合误差 / 分布外泛化问题**，不是 joint-embedding collapse。

### 5.2 它是否就比 JEPA 强？

**不能这样下结论。** 两者不是同一个 benchmark 上的模型：
- 我们没有训练过同数据的 JEPA baseline，没有“JEPA h60 = X，ENTIA h60 = Y”的对照；
- 我们拥有 9.4 万集 MuJoCo 状态真值；ENTIA 直接用它们做监督，信息条件比“只给像素/掩码”的 JEPA 强得多。
  在这种**有密集物理状态标签**的设定下，显式状态监督通常更样本高效，也不会遇到 joint-embedding 退化解；
  如果任务是“只有观测、没有状态标签、需要可迁移表征”，JEPA 的数据条件/卖点则更对口。
- 所以更准确的说法是：
  **ENTIA 在“已知完整状态、要预测未来显式物理状态”的任务上，避开了 JEPA 的联合嵌入塌陷问题，
  并且以当前数据量级更合适；但这不是“全面强于 JEPA”的证明。**
  要比较，必须在同一观测、同一数据、同一评测上训练一个 JEPA 基线。

### 5.3 如果以后想加 JEPA 元素

把 JEPA 作为**辅助正则**最合理：保留显式状态损失 + 解析积分器，另加“预测下一步实体 token 的 EMA target”
（stop-grad + 防坍缩项）。先用一个小权重验证 h60/h120 是否改善，再决定是否保留；
不要替换掉目前已经被验证的显式状态主损失。

参考：[I-JEPA (arXiv:2301.08243)](https://arxiv.org/abs/2301.08243) ·
[JEPAwiki: collapse prevention](https://huggingface.co/spaces/mishig/jepawiki/raw/2367b4a174581dddd277712025843dc75a3e7da4/wiki/concepts/collapse-prevention.md)
