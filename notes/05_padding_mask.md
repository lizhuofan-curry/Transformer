# 05. Padding Mask（填充掩码）学习笔记

> **返回导航**：[README.md](../README.md) | **配套代码**：[examples/05_padding_mask.py](../examples/05_padding_mask.py) | **上一篇**：[04. Multi-Head Attention](./04_multi_head_attention.md) | **下一篇**：[06. Add & Norm](./06_add_norm.md)

---

## 1. 前言与核心动机

在实际训练和推理中，为了利用 GPU 并行计算，我们总是把多条文本打包成一个 Batch（批次）一起送入模型。但同一批句子往往**长短不一**：
- 句子 1：`["今天", "天气", "真好"]`（长度 3）
- 句子 2：`["我", "在", "手写", "Transformer", "代码"]`（长度 5）

PyTorch 的张量必须是规整的矩形矩阵，因此短句子末尾必须用特殊的占位符 `<PAD>`（通常对应 Token ID `0`）补齐到同一长度：
- 句子 1 补齐后：`[12, 34, 56, 0, 0]`
- 句子 2：`[78, 90, 11, 22, 33]`

如果不做任何处理，Self-Attention 会让句子 1 里的 `"今天"` 去计算它和末尾两个 `<PAD>` 的相似度，甚至把注意力权重分给这些毫无意义的占位符，**污染有效词的语义表示**。

**Padding Mask（填充掩码）的核心作用**：标记出哪些位置是 `<PAD>`，在注意力计算执行 `softmax` 之前，把 `<PAD>` 对应位置的注意力分数设为 `-inf`（负无穷）。经过 `softmax` 后， $e^{-\infty} = 0$ ，这些无效位置的注意力权重就会彻底归零。

> [!TIP]
> **一句话直觉**：Padding Mask 就像考试发卷时的“**遮挡草稿纸**”——短句子后面为了对齐版面留了空白格（`<PAD>`），做注意力计算时必须把空白格盖住，不让模型把注意力浪费在空白上。

---

## 2. 核心代码与逻辑拆解

结合 [examples/05_padding_mask.py](../examples/05_padding_mask.py) 中的 `create_padding_mask` 函数，整个生成过程只有两步：

```python
# 第一步：标记有效位置（非 PAD 为 True/1，PAD 为 False/0）
valid_position_mask = (input_token_ids != pad_token_id)

# 第二步：拓展维度，适配多头注意力的广播要求
padding_mask = valid_position_mask.unsqueeze(1).unsqueeze(2)
```

在后续的注意力计算中（对应第 03 节的 Step 2）：

```python
scores = scores.masked_fill(mask == 0, float('-inf'))
```

凡是 `padding_mask` 中为 `0`（或 `False`）的位置，`scores` 都会被改写成 `-inf`，随后被 `F.softmax(scores, dim=-1)` 自动清零。

---

## 3. 重点疑问拆解

### ① 为什么一开始输入是 2 维 `[B, S]` 而不是 4 维？

在数据进入模型的第一站，我们拿到的是词表索引张量 `input_token_ids`，形状为 `(B, S)`（`B` 是批大小 `batch_size`，`S` 是序列长度 `seq_len`）。

- **此时还没有词向量和注意力头**：`input_token_ids` 只是整数编号，还没有经过 Embedding 层变成 3 维 `(B, S, d_model)`，更没有经过 Multi-Head Attention 的线性投影与拆头变成 4 维 `(B, num_heads, L, d_k)`。
- **2 维信息已完全够用**：要知道哪些位置是 `<PAD>`，只需要在 2 维整数矩阵里做一次 `input_token_ids != pad_token_id` 即可；如果等变成 3 维浮点向量再去判断，反而丢失了原始 Token ID 的直接标识。

---

### ② `scores` 是 4 维 `(B, num_heads, L, S)`，为什么掩码是 `[B, 1, 1, S]`？

在 Multi-Head Attention 中，注意力分数张量 `scores` 的 4 个维度分别代表：
- 第 0 维 `B`：样本数量（Batch）
- 第 1 维 `num_heads`：注意力头数
- 第 2 维 `L`：Query 的序列长度（正在发出查询的词）
- 第 3 维 `S`：Key 的序列长度（被查询、被关注的词）

通过 `.unsqueeze(1).unsqueeze(2)`，我们将 `[B, S]` 扩展成了 `[B, 1, 1, S]`。为什么中间两维刚好填 `1`？

| 维度 | `scores` 形状 | `padding_mask` 形状 | 为什么这样设计（广播语义） |
| :---: | :---: | :---: | :--- |
| 第 0 维 | `B` | `B` | 每个样本的句子长度不同，`<PAD>` 位置各异，必须逐样本独立对齐 |
| 第 1 维 | `num_heads` | `1` | 所有注意力头看到的原始句子相同，`<PAD>` 位置对**所有头**都一样，沿此维广播复制 `num_heads` 份 |
| 第 2 维 | `L` | `1` | 无论当前是第几个 Query 词去查表，Key 里的 `<PAD>` 都不允许被任何词看到，沿此维广播复制 `L` 份 |
| 第 3 维 | `S` | `S` | 精确对应 Key 序列的每一个位置，标记哪几列需要被屏蔽为 `-inf` |

#### 广播机制图解（以 `B=1, num_heads=2, L=3, S=4` 且第 4 个位置是 `<PAD>` 为例）

```text
原始输入 input_token_ids: [1, 4]
  [[12, 34, 56, 0]]
        │
        ▼  (input_token_ids != 0) + unsqueeze(1).unsqueeze(2)
padding_mask: [1, 1, 1, 4]
  [[[[True, True, True, False]]]]
        │
        │  PyTorch 自动广播 (Broadcast):
        │  第 1 维: 1 ──► num_heads (2)
        │  第 2 维: 1 ──► L (3)
        ▼
逻辑等价于 [1, 2, 3, 4]（每个头的 L×S 注意力矩阵，最后一列全被遮住）:
  Head 0:                    Head 1:
  Q0: [ ✓,  ✓,  ✓, -inf ]    Q0: [ ✓,  ✓,  ✓, -inf ]
  Q1: [ ✓,  ✓,  ✓, -inf ]    Q1: [ ✓,  ✓,  ✓, -inf ]
  Q2: [ ✓,  ✓,  ✓, -inf ]    Q2: [ ✓,  ✓,  ✓, -inf ]
```

> [!NOTE]
> **注意遮挡方向**：Padding Mask 遮挡的是 **Key 的维度（最后一维 `S`）**，即在注意力矩阵中表现为“**整列**被设为 `-inf`”。这样无论哪个 Query 去查询，分给 `<PAD>` 列的权重永远是 `0`。

---

### ③ 为什么要做成 `[B, 1, 1, S]` 而不是直接生成 `[B, num_heads, L, S]`？

1. **极度省内存 / 显存**：
   - 如果显式复制成 `[B, num_heads, L, S]`，元素数量会瞬间膨胀 `num_heads * L` 倍（例如 `8 * 512 = 4096` 倍）。
   - 保持 `[B, 1, 1, S]` 时，内存中只存了 `B * S` 个元素。PyTorch 的广播机制在底层通过将对应维度的步幅（`stride`）设为 `0` 来虚拟复用数据，**几乎不消耗额外显存**。
2. **通用性强，适配多种注意力场景**：
   - **解耦模型超参数**：`create_padding_mask` 不需要提前知道模型有几个头（`num_heads`），也不需要知道 Query 长度 `L`。
   - **天然兼容 Cross-Attention**：在编码器-解码器交叉注意力中，Query 来自目标语言（长度 `L`），Key 来自源语言（长度 `S`），此时 `L != S`；第 2 维设为 `1` 可以自动广播适配任意 `L`。
   - **方便与其他掩码组合**：后续如果同时需要 Padding Mask（`[B, 1, 1, S]`）和 Causal Mask（`[1, 1, L, L]`），直接用逻辑与 `&` 就能广播合并成 `[B, 1, L, L]`。

---

## 4. 追根溯源：`0`（PAD）是在哪里对齐产生的？

在手写示例 [examples/05_padding_mask.py](../examples/05_padding_mask.py) 中，我们直接构造了带有 `0` 的张量 `input_token_ids`。但在真实工程项目中，这些 `0` 是在**数据预处理与批加载（DataLoader）阶段**自动对齐产生的，最常见有两种方式：

### 方式一：Hugging Face `Tokenizer` 自动补齐
使用 `transformers` 库加载分词器时，只需传入 `padding=True`（按当前 Batch 最长句补齐）或 `padding="max_length"`：

```python
encoded = tokenizer(
    ["今天天气真好", "我在手写 Transformer 代码"],
    padding=True,
    return_tensors="pt"
)
# encoded["input_ids"]      -> 形状 [B, S]，短句末尾自动补入 tokenizer.pad_token_id（通常为 0）
# encoded["attention_mask"] -> 形状 [B, S]，有效位为 1，PAD 位为 0
```

### 方式二：PyTorch `DataLoader` 的 `collate_fn` + `pad_sequence`
在从零手写训练流水线时，Dataset 每次返回的单条样本长度各不相同，DataLoader 默认的堆叠函数会报错。此时需要自定义 `collate_fn`，用 `torch.nn.utils.rnn.pad_sequence` 做动态对齐：

```python
from torch.nn.utils.rnn import pad_sequence

def collate_fn(batch_token_ids):
    # batch_token_ids 是包含 B 个不同长度 1D Tensor 的列表
    # batch_first=True 输出 [B, S]，短句末尾自动用 padding_value=0 补齐
    return pad_sequence(batch_token_ids, batch_first=True, padding_value=0)
```

### 从原始文本到 Mask 的完整流水线

```text
原始文本列表 (长度不一)
  ["今天天气真好", "我在手写 Transformer 代码"]
          │
          ▼  分词 + 对齐 (Tokenizer padding=True / collate_fn + pad_sequence)
input_token_ids: [B, S]
  [[12, 34, 56, 0, 0], [78, 90, 11, 22, 33]]
          │
          ▼  create_padding_mask(input_token_ids, pad_token_id=0)
padding_mask: [B, 1, 1, S]
  [[[[1, 1, 1, 0, 0]]], [[[1, 1, 1, 1, 1]]]]
          │
          ▼  送入 Multi-Head Attention (自动广播到 [B, num_heads, L, S])
scores.masked_fill(padding_mask == 0, float('-inf'))
          │
          ▼  F.softmax(scores, dim=-1)
<PAD> 位置权重彻底变为 0，不参与后续 Value 加权求和
```

---

## 5. 总结与延伸思考

* **本节核心**：Padding Mask 通过 `input_token_ids != pad_token_id` 识别填充位，并利用 `.unsqueeze(1).unsqueeze(2)` 构造 `[B, 1, 1, S]` 形状的轻量掩码，借助 PyTorch 广播机制在零额外内存开销下屏蔽多头注意力中的 `<PAD>` 列。
* **延伸思考（下一节预告）**：Padding Mask 解决的是“**不看末尾补齐的无效空白**”（Encoder 和 Decoder 都需要）。但在像 GPT 这样的自回归解码器（Decoder）中，模型在预测第 `t + 1` 个词时，绝不能提前偷看第 `t + 1` 个及之后的“**未来词**”。下一节我们将学习 **Causal Mask（因果掩码 / 下三角掩码）**，看看如何防止模型在训练时“作弊”。
