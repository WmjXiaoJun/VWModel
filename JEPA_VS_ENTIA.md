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
