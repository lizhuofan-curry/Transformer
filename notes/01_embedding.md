# 01. Token Embedding（词嵌入）学习笔记

> **返回导航**：[README.md](../README.md) | **配套代码**：[examples/01_embedding.py](../examples/01_embedding.py) | **下一篇**：[02. Positional Encoding](./02_positional_encoding.md)

---

## 1. 前言与核心动机

电脑看不懂汉字（如“我”、“爱”、“苹果”），只能处理数字。

1. **第一步（分词）**：分词器（Tokenizer）先把每个词映射成一个整数编号，称为 **Token ID**（例如：“我” → `15`，词表大小 $V = 30000$）。
2. **第二步（词嵌入）**：单纯的整数编号没有语义关系（编号 `15` 和 `16` 并不代表意思相近）。因此需要 `nn.Embedding` 层，把每个离散的整数编号映射成一个连续的 $d_{\text{model}}$ 维向量（原论文中 $d_{\text{model}} = 512$）。

> [!TIP]
> **一句话直觉**：可以把 `nn.Embedding(30000, 512)` 想象成一张 **30000 行 × 512 列的可训练大字典**。
> - 每一行对应词表里的一个词；
> - 每一行有 512 个小数，就像这个词的“512 项特征档案”；
> - 查表时，输入 Token ID，就取出对应那一行的 512 维向量。

---

## 2. 数学维度与代码对齐

结合 [examples/01_embedding.py](../examples/01_embedding.py) 的核心实现：

```python
vocab_size = 30000
d_model = 512
embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)

input_ids = torch.randint(1, vocab_size, (2, 10))
embedded = embedding(input_ids)
embedded_scaled = embedded * (d_model ** 0.5)
```

每一步的张量维度变化如下：

| 步骤 | 数学维度表示 | 示例形状 | 含义说明 |
| :--- | :--- | :--- | :--- |
| 词表权重矩阵 $W_E$ | $W_E \in \mathbb{R}^{V \times d_{\text{model}}}$ | `[30000, 512]` | 可训练参数，存着所有词的向量 |
| 输入 Token ID | $\text{ids} \in \mathbb{Z}^{B \times L}$ | `[2, 10]` | 2 句话，每句话 10 个词的编号 |
| 查表输出 $E$ | $E \in \mathbb{R}^{B \times L \times d_{\text{model}}}$ | `[2, 10, 512]` | 每个词变成了 512 维词向量 |
| 缩放输出 $E_{\text{scaled}}$ | $E_{\text{scaled}} = E \cdot \sqrt{d_{\text{model}}}$ | `[2, 10, 512]` | 形状不变，数值按比例放大 |

### 两个关键工程细节

1. **为什么 `torch.randint(1, vocab_size, (2, 10))` 从 `1` 开始而不是 `0`？**
   - 通常约定 `0` 作为 `pad_token_id`（把短句子补齐到相同长度的占位符）。模拟有效词时避开 `0`。
2. **为什么要乘以 $\sqrt{d_{\text{model}}}$（即 `d_model ** 0.5`）？**
   - 遵循原始 Transformer 论文（*Attention Is All You Need*）的设计。

> [!IMPORTANT]
> **为什么要缩放词向量？**
> 下一步要把**词向量**和**位置编码**（数值范围在 $[-1, 1]$）直接相加。词向量初始化时数值往往偏小，乘以 $\sqrt{d_{\text{model}}}$ 可以放大词向量，避免词义信息在相加时被位置编码“淹没”，保持两者量级平衡。

---

## 3. 高频疑问 Q&A

### Q1：Embedding 是怎么更新的？为什么前向传播里看不到更新？

这是刚接触 PyTorch 时最容易困惑的问题，核心要记住 **3 点**：

1. **`forward` 只管算输出，永远不管更新参数**：一次完整的训练固定分成 4 步——前向传播（`model(x)`）→ 计算损失（`loss_fn`）→ 反向传播（`loss.backward()`）→ 更新参数（`optimizer.step()`）。`examples/` 里只是单模块功能测试，只跑了第 1 步。
2. **可训练的词向量存在 `nn.Embedding` 里**：测试位置编码时写的 `x = torch.randn(2, 10, 512)` 只是假数据；真实模型里 `x` 是从 `nn.Embedding` 查表出来的。
3. **加上固定的位置编码不会妨碍 Embedding 更新**：设 $y = x + c$（$c$ 为固定位置编码），求导得 $\frac{\partial y}{\partial x} = 1$，梯度会原封不动地穿过加法传回 `nn.Embedding`。

**10 行代码看懂完整更新闭环**：

```python
embedding = nn.Embedding(num_embeddings=1000, embedding_dim=512)
pos_encoder = PositionalEncoding(d_model=512, max_len=100)
optimizer = torch.optim.Adam(embedding.parameters(), lr=1e-3)

token_ids = torch.randint(0, 1000, (2, 10))

x = embedding(token_ids)       # 1. 查表得到词向量（带梯度追踪）
output = pos_encoder(x)        # 2. 加上固定的位置编码
loss = output.sum()            # 3. 模拟计算损失

optimizer.zero_grad()          # 清空旧梯度
loss.backward()                # 4. 反向传播：梯度穿过 pos_encoder 传回 embedding
optimizer.step()               # 5. 真正更新 embedding 权重，让词向量更贴合语义
```

---

## 4. 总结与延伸思考

* **本节核心**：`nn.Embedding` 完成了从“离散文字编号”到“连续语义向量”的跨越，是整个 Transformer 的第一扇门。
* **延伸思考**：在完整 Transformer 中，输入端的 Embedding 权重矩阵 $W_E \in \mathbb{R}^{V \times d_{\text{model}}}$ 和最终输出端预测下一个词的线性层权重往往会做**权重共享（Weight Tying）**，既减少大量参数，又能提升语言模型效果（后续会在完整模型章节实现）。
