# 14. Transformer 训练工程体系学习笔记

> **返回导航**：[README.md](../README.md) | **配套代码**：[examples/11_train_transformer.py](../examples/11_train_transformer.py) | **上一篇**：[13. 解码策略与推理优化](./13_decoding_and_inference.md) | **下一篇**：[15. 完整 Transformer 模型组装](./15_full_transformer.md)

---

## 1. 前言：从“搭好积木”到“真正训练收敛”

搭完 Transformer 的前向网络结构只是万里长征的一半。深层 Transformer 对超参数和数值范围极其敏感——如果直接拿朴素的 `SGD` 或固定学习率的 `Adam` 硬训，模型大概率会在前几百步内遭遇梯度爆炸或彻底卡在局部鞍点学不动。

从 2017 年原论文到今天的百亿参数大模型，工业界沉淀出了一套黄金训练配方：**交叉熵（忽略 `<PAD>`）+ 标签平滑 + AdamW + Warmup & 余弦退火调度 + AMP 混合精度 + 梯度裁剪 + 梯度检查点**。本章将这 7 大支柱一次性彻底拆透。

```text
准备批次数据: src, tgt_input = full[:, :-1], tgt_label = full[:, 1:]
     │
     ▼
1. autocast 混合精度前向传播 ──► 产出 logits: (B, L_tgt, V)
     │                          计算 CrossEntropyLoss (含 ignore_index 与 label_smoothing)
     ▼
2. scaler.scale(loss).backward() ──► 放大 Loss 反向传播，防止 FP16 梯度下溢
     │
     ▼
3. scaler.unscale_(optimizer) + clip_grad_norm_(max_norm=1.0) ──► 还原真实尺度后做梯度裁剪
     │
     ▼
4. scaler.step(optimizer) + scaler.update() + scheduler.step() ──► AdamW 更新权重与学习率
```

---

## 2. 训练目标：交叉熵损失与标签平滑（Label Smoothing）

### 2.1 序列交叉熵损失与 `ignore_index`
在 Teacher Forcing 并行训练下，模型一次性输出整批所有时间步的原始打分 `logits`，形状为 `(B, S_tgt, V)`；监督标签 `tgt_label` 形状为 `(B, S_tgt)`。

如果某个位置真实词的预测概率是 $P(y_t \mid y_{<t}, x)$，该位置的损失就是 $-\log P$（例如预测概率 `0.70` → 损失 `0.357`；预测概率 `0.85` → 损失 `0.163`，越准损失越小），整批总损失是所有**有效非填充位置**的平均值：

```python
criterion = nn.CrossEntropyLoss(
    ignore_index=pad_token_id,  # 关键 1：跳过所有 <PAD> 填充位，不计入损失也不回传梯度
    label_smoothing=0.1         # 关键 2：原论文标配 ε = 0.1 的标签平滑
)

# 展平前两维对齐接口：(B * S_tgt, V) vs (B * S_tgt,)
loss = criterion(logits.view(-1, vocab_size), tgt_label.view(-1))
```

> [!IMPORTANT]
> **为什么要加 `ignore_index=pad_token_id`？**
> 一个 Batch 里短句末尾补了大量 `<PAD>`。如果不忽略它们，模型会花费一多半的精力去学“预测 `<PAD>`”，不仅冲淡真实语义梯度，还会诱导模型在推理时过早终止或胡乱输出空白符。

### 2.2 标签平滑（Label Smoothing）：不让模型“过于自信”
传统的 One-Hot 硬标签是“非黑即白”：`[0, 1, 0, 0, 0]`。为了把正确词的概率推向极致的 `1.0`，模型被迫把正确词的 logit 推向 $+\infty$、其他同义候选词推向 $-\infty$，极易导致**严重过拟合与校准恶化**。

**Label Smoothing** 将硬标签软化（原论文取 $\epsilon = 0.1$，翻译任务 BLEU 通常稳定提升 `0.5 ~ 1.0`）：

$$y_i^{\text{smooth}} = \begin{cases} 1 - \epsilon, & i = \text{target} \\ \dfrac{\epsilon}{V - 1}, & i \neq \text{target} \end{cases}$$

以 $V = 5, \epsilon = 0.1$ 为例，原本的 `[0, 1, 0, 0, 0]` 变为 **`[0.025, 0.900, 0.025, 0.025, 0.025]`**——相当于温和地告诉模型：“选第 2 个词拿 90% 的分就够了，给近义词留一点余地，别把分数拉得太极端！”

---

## 3. 优化器与学习率调度：AdamW + Warmup

### 3.1 为什么现代大模型全用 `AdamW` 而不是经典 `Adam`？
- 经典 `Adam` 实现 `weight_decay` 时，是把 L2 正则项 $\frac{\lambda}{2}\|\theta\|^2$ 直接加进 Loss 里求导。这会导致权重衰减项也被除以了自适应梯度二阶矩 $\sqrt{v_t}$——梯度越大的参数，受到的正则惩罚反而被缩小了，正则化效果大打折扣。
- **`AdamW`（解耦权重衰减）**：把自适应梯度更新与权重衰减彻底拆开，每一步直接令参数按比例收缩 $\theta_t \leftarrow \theta_t - \eta \lambda \theta_{t-1}$，泛化能力显著强于经典 `Adam`：

```python
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=3e-4,            # 峰值学习率 (Peak LR)
    betas=(0.9, 0.98),  # 原论文经典动量配置：β2=0.98 对注意力梯度的剧烈波动更稳健
    eps=1e-9,
    weight_decay=0.1    # 解耦权重衰减系数
)
```

### 3.2 学习率调度：为什么没有 Warmup 就会训崩？
训练刚开始的第 1 步：
1. 模型所有参数都是随机初始化的，算出的梯度方向噪声极大；
2. `AdamW` 内部的二阶动量统计量 $v_t$ 刚开始采样极少、方差估计严重失真；
3. 在 Post-Norm 结构中，深层残差经过 `LayerNorm` 放大了初期梯度波动。

如果一上来就用满血的峰值学习率（如 `3e-4`），前几十步的巨大步幅会直接把权重踹飞到梯度死区！因此必须先做 **Warmup（学习率预热）**：让学习率从接近 `0` 线性爬升几千步，等二阶动量统计稳定、浅层分布理顺后，再平缓衰减。

#### 两种主流调度方案对比

| 调度方案 | 数学规律 / PyTorch 组件 | 适用场景 |
| :--- | :--- | :--- |
| **1. 原论文 Noam 调度** | $\text{lr} = d_{\text{model}}^{-0.5} \cdot \min\left(\text{step}^{-0.5},\; \text{step} \cdot \text{warmup}^{-1.5}\right)$ | 无需预设总训练步数，前 `warmup` 步线性上升，之后按 $\text{step}^{-0.5}$ 衰减 |
| **2. Warmup + Cosine Decay（现代 LLM 标配）** | `SequentialLR([LinearLR, CosineAnnealingLR], milestones=[warmup_steps])` | **已知总训练步数 `total_steps`** 时收敛精度更高，沿平滑余弦曲线降至 `eta_min`（通常为峰值 LR 的 `3% ~ 10%`） |

```python
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

warmup_steps = 2000
total_steps = 100000

warmup_scheduler = LinearLR(optimizer, start_factor=1e-8 / 3e-4, total_iters=warmup_steps)
cosine_scheduler = CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-5)

scheduler = SequentialLR(
    optimizer,
    schedulers=[warmup_scheduler, cosine_scheduler],
    milestones=[warmup_steps]
)
```

> [!TIP]
> **Warmup 步数工程经验值**：小模型（`< 100M`）常取总步数的 `1% ~ 5%`（约 `500 ~ 2,000` 步）；中大模型（`> 1B`）常取总步数的 `0.5% ~ 2%`（约 `2,000 ~ 10,000` 步）。

---

## 4. 算力、显存与稳定性三剑客：AMP、梯度裁剪与检查点

### 4.1 自动混合精度训练（AMP：显存减半，提速 2～4 倍）
- **分工原则**：
  - **大矩阵乘法 / 线性投影**（算力大头）自动切到 **FP16 / BF16**（16 位半精度，激活显存减半并触发 GPU Tensor Core 硬件加速）；
  - **数值敏感操作**（`Softmax`、`LayerNorm`、`CrossEntropyLoss` 及主权重累加）由 `torch.amp.autocast` 自动保留为 **FP32**（32 位单精度）。
- **为什么 FP16 必须配 `GradScaler`？**
  FP16 能表示的最小正数约为 $6 \times 10^{-8}$，深层网络极微小的梯度（如 $10^{-9}$）在 FP16 下会直接变成 `0`（梯度下溢）。`GradScaler` 在 `backward()` 前先把 Loss 乘以一个大倍数（如 `65536`）把梯度整体托出下溢区，更新权重前再除回来（若硬件支持 **BF16**，因其指数位与 FP32 相同不会下溢，甚至可省去 `GradScaler`）。

### 4.2 梯度裁剪（Gradient Clipping：给步幅装上安全阀）
当遇到极端脏数据或偶发数值尖峰导致全局梯度 L2 范数 $\|g\|_2 > \text{max\_norm}$（常取 `1.0`）时，将所有梯度等比例缩小：

$$g \leftarrow g \times \frac{\text{max\_norm}}{\|g\|_2}$$

**几何直觉**：**只限制迈步的步幅上限，绝不篡改梯度下降的方向**！

#### AMP + 梯度裁剪的标准 7 步黄金顺序（顺序错了必出 Bug！）

```python
scaler = torch.amp.GradScaler("cuda")

for src, tgt_input, tgt_label in dataloader:
    optimizer.zero_grad()                                              # 1. 清空旧梯度

    with torch.amp.autocast(device_type="cuda", dtype=torch.float16):  # 2. 混合精度前向
        logits = model(src, tgt_input)
        loss = criterion(logits.view(-1, vocab_size), tgt_label.view(-1))

    scaler.scale(loss).backward()                                      # 3. 放大 Loss 后反向传播

    scaler.unscale_(optimizer)                                         # 4. 关键！裁剪前必须先把梯度缩回真实尺度
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)   # 5. 在真实尺度上执行梯度裁剪

    scaler.step(optimizer)                                             # 6. 安全更新参数（若遇 NaN 自动跳过本步）
    scaler.update()                                                    # 7. 动态调整下一轮缩放倍数
    scheduler.step()                                                   # 8. 推进学习率调度器
```

> [!WARNING]
> **绝对不能漏掉第 4 步 `scaler.unscale_(optimizer)`！**
> 如果没做 `unscale_` 就直接调 `clip_grad_norm_(..., max_norm=1.0)`，此时梯度还带着 `65536` 倍的放大系数，会被误判成“梯度爆炸”而遭到暴力砍小 `65536` 倍，导致参数彻底更新不动！

### 4.3 梯度检查点（Gradient Checkpointing：用 ~25% 算力换 60%+ 显存）
训练长文本深层模型时，显存最大的吞金兽往往不是模型权重，而是前向传播为了给反向求导留底而保存的**每一层中间激活张量**。
- **核心机制**：前向传播时**故意扔掉**子层内部的中间激活值，只保留层入口的“检查点”；等到反向传播算到这一层时，临时从检查点把这一小段前向重新算一遍。
- **工程性价比**：激活显存占用直降 **60% 以上**，而总训练耗时仅增加约 **20%～30%**（PyTorch 2.0+ 推荐显式传入 `use_reentrant=False`）：

```python
from torch.utils.checkpoint import checkpoint

# 在 EncoderLayer / DecoderLayer 前向传播中按需包裹重显存子层
attn_out = checkpoint(layer, x, mask, use_reentrant=False)
```

---

## 5. 实战闭环：变长序列翻转训练（[examples/11_train_transformer.py](../examples/11_train_transformer.py)）

理论零件齐备后，我们在 [examples/11_train_transformer.py](../examples/11_train_transformer.py) 中用自己手写的 `Transformer`（`d_model=64, num_heads=4, 2 层`，`VOCAB_SIZE=50`）跑通了一个 **变长序列翻转** 端到端训练闭环（输入 `[11, 22, 33, 44, 19]` → 模型需学会倒序输出 `[1, 19, 44, 33, 22, 11, 2]` 并自动吐出 `<EOS>` 终止）：

- **训练前**：未训练的随机权重陷入复读死循环（`[1, 3, 3, 3, ...]`）。
- **400 步 vs 2000 步调参观察**：
  - 训练 `400` 步（`peak_lr=1e-3`）时 Loss 仅降至 `2.21`，模型已学会抓末尾词翻到最前并吐出 `<EOS>`，但中间位置仍有漏词；
  - 将 `total_steps` 提升至 `2000`、`warmup_steps=150`、`peak_lr=2e-3` 后，学习率沿 `LinearLR` 升温至 `0.002000` 再经 `CosineAnnealingLR` 平滑退火至 `0.000010`，Loss 从 `4.4767` 一路稳步收敛至 `0.79 ~ 0.80`（贴近 `label_smoothing=0.1` 的理论下限），3 条全新测试序列全部 **100% 精准翻转并主动终止**。
- **延伸对照**：关于动量、自适应学习率（Adam）与学习率调度背后的动力学直觉，可结合新版《动手学深度学习》（`https://zh.d2l.ai/`）第 12 章《优化算法》对照加深理解。

---

## 6. 总结与延伸思考

- **本节核心**：掌握了让 Transformer 从随机初始化稳定收敛的完整工程闭环——`CrossEntropyLoss(ignore_index, label_smoothing=0.1)` 定目标、`AdamW + Warmup/Cosine` 控优化、`AMP + unscale_ + clip_grad_norm_ + Checkpointing` 提效率保稳定。
- **收官预告**：所有底层零件、解码器、输出头、推理策略与训练配方现已全部就位！最后一章（第 15 章），我们将把 `TransformerEncoder`、`TransformerDecoder` 与 `TransformerOutputLayer` 总装成完整的端到端 **Transformer**，并算清整台机器的每一笔维度流转与参数账本！
