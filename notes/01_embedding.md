# 01. Token Embedding（词嵌入）详细学习笔记

> **返回导航**：[README.md](../README.md) | **配套代码**：[examples/01_embedding.py](../examples/01_embedding.py) | **下一篇**：[02. Positional Encoding](./02_positional_encoding.md)

---

## 1. 为什么需要 Embedding？

电脑看不懂汉字（如“我”、“爱”、“苹果”），只能处理数字。

1. 分词器（Tokenizer）会先把每个词映射成一个整数编号，称为 **Token ID**（例如：“我” → `15`，词表总大小 `vocab_size = 30000`）。
2. 但单纯的整数编号没有语义关系（编号 `15` 和 `16` 并不代表意思相近）。
3. 因此需要 `nn.Embedding` 层，把每个离散的整数编号映射成一个 **`d_model` 维的连续向量**（原论文中 `d_model = 512`）。

**直观理解**：`nn.Embedding(30000, 512)` 就像一张 **30000 行 × 512 列的可训练大字典**：
- 每一行对应词表里的一个词；
- 每一行有 512 个小数，就像这个词的“512 项特征档案”；
- 查表时，输入 Token ID，就取出对应那一行的 512 维向量。

---

## 2. 代码逐行拆解与维度变化

结合 `examples/01_embedding.py`：

```python
vocab_size = 30000
d_model = 512
embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=d_model)

input_ids = torch.randint(1, vocab_size, (2, 10))
embedded = embedding(input_ids)
embedded_scaled = embedded * (d_model ** 0.5)
```

数据形状流转如下：

```text
input_ids:       torch.Size([2, 10])        -> B=2（2句话）, L=10（每句10个词的编号）
      │
      ▼ embedding(input_ids)  查表
embedded:        torch.Size([2, 10, 512])   -> 每个词变成一个 512 维向量
      │
      ▼ * sqrt(512)           缩放
embedded_scaled: torch.Size([2, 10, 512])   -> 形状不变，数值按比例放大
```

### 代码里的 2 个细节
1. **为什么 `torch.randint(1, vocab_size, (2, 10))` 从 `1` 开始而不是 `0`？**
   - 通常约定 `0` 作为 `pad_token_id`（用来把短句子补齐到相同长度的占位符）。
   - 这里模拟的是有效词，所以避开了 `0`。
2. **为什么要乘以 $\sqrt{d_{\text{model}}}$（即 `d_model ** 0.5`）？**
   - 原始 Transformer 论文（*Attention Is All You Need*）的做法。
   - 下一步要把**词向量**和**位置编码**（数值范围在 $[-1, 1]$）直接相加。
   - 放大词向量可以避免词义信息在相加时被位置编码“淹没”，保持词义与位置信息在数值量级上的平衡。

---

## 3. 重点疑问解答：Embedding 是怎么更新的？为什么前向传播里看不到更新？

这是初学者最容易困惑的地方，需要打通 **PyTorch 训练的 3 个核心机制**：

### ① `forward`（前向传播）永远不负责更新参数
PyTorch 的一次完整训练分成固定的 4 步：
1. **前向传播**：`out = model(x)` —— 只负责把输入算成输出。
2. **计算损失**：`loss = loss_fn(out, label)` —— 算预测结果和真实答案差多少。
3. **反向传播**：`loss.backward()` —— 自动求导，算出每个可训练参数的梯度。
4. **更新参数**：`optimizer.step()` —— 优化器根据梯度去修改参数（包括 Embedding 里的词向量）。

`examples/` 里的示例只是**单模块功能测试**（用来检查维度和逻辑对不对），只跑了第 1 步，没有写损失函数和优化器，所以看不到更新过程。

### ② 真正可训练的词向量保存在 `nn.Embedding` 里
在测试 `PositionalEncoding` 时写的 `x = torch.randn(2, 10, 512)` 只是为了省事生成的随机假数据。
在完整的 Transformer 里，数据链路是：
`token_ids` → **`nn.Embedding`（可训练权重表）** → `x` → `PositionalEncoding`（固定位置编码） → 后续注意力层。

### ③ 加上固定的位置编码，不会妨碍 Embedding 更新
设输出 $y = x + c$（$x$ 是词向量，$c$ 是固定的位置编码常量），求导可得：

$$\frac{\partial y}{\partial x} = 1$$

梯度会**原封不动地穿过加法**，继续回传到前面的 `nn.Embedding` 层去更新词向量；而位置编码本身不需要梯度，保持不变。

### 完整训练闭环示意（10 行代码看全貌）

```python
embedding = nn.Embedding(num_embeddings=1000, embedding_dim=512)
pos_encoder = PositionalEncoding(d_model=512, max_len=100)
optimizer = torch.optim.Adam(embedding.parameters(), lr=1e-3)

token_ids = torch.randint(0, 1000, (2, 10))

# --- 一次完整的训练更新 ---
x = embedding(token_ids)       # 1. 查表得到词向量（带梯度追踪）
output = pos_encoder(x)        # 2. 加上固定的位置编码
loss = output.sum()            # 3. 模拟计算损失

optimizer.zero_grad()          # 清空上一轮梯度
loss.backward()                # 4. 反向传播：梯度穿过 pos_encoder 传回 embedding
optimizer.step()               # 5. 真正更新 embedding 权重，让词向量更贴合语义！
```
