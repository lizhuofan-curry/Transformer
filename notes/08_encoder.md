# 08. Transformer Encoder（完整编码器）学习笔记

> **返回导航**：[README.md](../README.md) | **配套代码**：[src/transformer_course/encoder.py](../src/transformer_course/encoder.py) | **上一篇**：[07. Feed-Forward Network](./07_ffn.md) | **下一篇**：[09. Causal Mask 与 Decoder 机制](./09_causal_mask.md)

---

## 1. 前言与核心动机

前面我们分别手写了词嵌入、位置编码、自注意力、多头注意力、Padding Mask、Add & Norm 和 FFN，它们就像一台机器里的各个独立零件。

在 [src/transformer_course/encoder.py](../src/transformer_course/encoder.py) 中，我们完成了从 **单个零件组装** 到 **完整整机运行** 的两级封装：
1. **`EncoderLayer`（编码器核心层）**：把多头自注意力、Padding Mask、Add & Norm 与 FFN 组装成一台完整运转的“特征加工模块”。
2. **`TransformerEncoder`（完整编码器）**：在输入端接上 Token Embedding 与 Positional Encoding，中间用 `nn.ModuleList` 串联堆叠 `N = 6` 个 `EncoderLayer`，最后接上 `final_norm`，实现从离散 `input_ids` 到高维上下文语义表示的端到端处理。

> [!TIP]
> **一句话直觉**：
> - 单个 `EncoderLayer` 内部只干两件大事：**先开会交流**（Multi-Head Self-Attention + Add & Norm，用 Padding Mask 屏蔽填充位），**再各自消化**（FFN + Add & Norm，每个词独立做非线性加工）。
> - 完整 `TransformerEncoder` 则是把所有词先“翻译成带位置信息的向量”，再送入 **6 轮深度研讨会**（6 层 `EncoderLayer` 串联），逐层提炼出融合上下文的语义表示。

---

## 2. 单层 `EncoderLayer` 结构与数据流转

`EncoderLayer` 实现的是原论文标准的 **Post-Norm** 结构：

```text
输入 x (B, L, d_model)
   │
   ├─────────────────────────┐ (残差直连)
   ▼                         │
多头自注意力 (带 Padding Mask)  │
   ▼                         │
Dropout                      │
   ▼                         │
  (+) ◄──────────────────────┘
   ▼
LayerNorm (norm1)
   │
   ├─────────────────────────┐ (残差直连)
   ▼                         │
Position-wise FFN            │
   ▼                         │
Dropout                      │
   ▼                         │
  (+) ◄──────────────────────┘
   ▼
LayerNorm (norm2)
   ▼
输出 x (B, L, d_model)
```

以测试代码 `B = 4`、`L = 32`、`d_model = 512`、`num_heads = 8`、`d_ff = 2048` 为例，单层内部关键张量流转如下：

| 阶段 | 核心操作 | 张量形状变化 | 说明 |
| :--- | :--- | :--- | :--- |
| **投影与拆头** | `W_q/k/v` + `view` + `transpose` | `(4, 32, 512)` → `(4, 8, 32, 64)` | 拆成 8 个头并行计算，每个头 `d_k = 64` |
| **缩放点积注意力** | `scale_dot_product_attention` | `(4, 8, 32, 64)` → `(4, 8, 32, 64)` | 配合 `(4, 1, 1, 32)` 掩码屏蔽 `<PAD>` 位 |
| **拼头与输出投影** | `transpose` + `contiguous` + `view` + `W_o` | `(4, 8, 32, 64)` → `(4, 32, 512)` | 融合 8 个头的语义信息，恢复 `d_model` |
| **子层 1 Add & Norm** | `norm1(x + dropout_attn(attn_output))` | `(4, 32, 512)` | 残差相加后归一化 |
| **子层 2 FFN + Add & Norm** | `norm2(x + dropout_ffn(ffn(x)))` | `(4, 32, 512)` → `(4, 32, 2048)` → `(4, 32, 512)` | 升维 4 倍再降维，输出形状与输入完全一致 |

> [!NOTE]
> **为什么 `EncoderLayer` 的输入和输出形状必须完全一致？**
> 只有保证输入、输出都是 `(B, L, d_model)`，第 1 层的输出才能无缝喂给第 2 层、第 3 层……实现任意深度的 `N` 层堆叠（同时也是残差连接 `x + sublayer_out` 能直接相加的前提）。

---

## 3. 完整 `TransformerEncoder` 端到端架构

`TransformerEncoder` 将输入表示层、多层堆叠编码器与最终归一化串联起来，直接接收二维整数序列 `input_ids (B, L)`：

```text
输入 input_ids (B, L)
   │
   ├─────────────────────────────────────────────┐ (生成 Padding Mask)
   ▼                                             ▼
TokenEmbedding (padding_idx=pad_token_id)   (input_ids != pad_token_id)
   │  (B, L, d_model)                            │  .unsqueeze(1).unsqueeze(2).float()
   ▼                                             ▼
乘以 sqrt(d_model)                          mask (B, 1, 1, L)
   │  (B, L, d_model)                            │
   ▼                                             │
PositionalEncoding (+ pe + Dropout)              │
   │  (B, L, d_model)                            │
   ▼                                             │
┌──────────────────────────────────────────┐     │
│ nn.ModuleList 堆叠 6 层 EncoderLayer      │◄────┘
│   for layer in self.layers:              │
│       x = layer(x, mask)                 │
└──────────────────────────────────────────┘
   │  (B, L, d_model)
   ▼
final_norm (LayerNorm)
   │
   ▼
输出上下文表示 (B, L, d_model)
```

以 `src/transformer_course/encoder.py` 中的默认参数（`vocab_size = 30000`、`d_model = 512`、`num_heads = 8`、`d_ff = 2048`、`num_layers = 6`、`pad_token_id = 0`）和模拟输入 `B = 4`、`L = 32` 为例，端到端流转如下：

| 步骤 | 模块 / 操作 | 维度变化 | 核心细节 |
| :--- | :--- | :--- | :--- |
| **1. 生成掩码** | `(input_ids != self.pad_token_id).unsqueeze(1).unsqueeze(2).float()` | `(4, 32)` → `(4, 1, 1, 32)` | 标记有效 Token（`1.0`）与填充位（`0.0`） |
| **2. 词嵌入与缩放** | `self.token_embedding(input_ids) * (self.d_model ** 0.5)` | `(4, 32)` → `(4, 32, 512)` | 设置 `padding_idx` 冻结填充位嵌入；乘以 $ \sqrt{d_{model}} $ 对齐位置编码量级 |
| **3. 位置编码** | `self.positional_encoding(x)` | `(4, 32, 512)` + `(1, 32, 512)` → `(4, 32, 512)` | 广播相加 `pe[:, :L, :]` 后执行 Dropout |
| **4. 6 层堆叠** | `for layer in self.layers: x = layer(x, mask)` | `(4, 32, 512)` → `(4, 32, 512)` | 通过 `nn.ModuleList` 依次经过 6 个独立 `EncoderLayer` |
| **5. 最终归一化** | `self.final_norm(x)` | `(4, 32, 512)` → `(4, 32, 512)` | 稳定最终输出的上下文特征分布 |

在默认配置下，整个 `TransformerEncoder` 的总参数量为 `34,275,328`（约 **3428 万**，其中词嵌入表 `30000 × 512` 占 1536 万，6 层 `EncoderLayer` 约占 1891 万）。

---

## 4. 高频核心 Q&A（工程细节与底层直觉）

### Q1：为什么不能在 `__init__` 里写嵌套局部函数（必须挪成类方法）？

在重构前，曾把 `def scale_dot_product_attention(...)` 缩进写在了 `def __init__` 里面再绑到 `self` 上。这种写法有两个隐患：
1. **无法序列化保存完整模型**：用 `torch.save(model, "model.pt")` 保存整个模型对象时，Python 底层的 `pickle` 只认识写在类最外层的正式方法，不认识藏在 `__init__` 里的局部函数，会直接报错 `Can't pickle local object`。
2. **每次实例化都重复创建函数对象**。

**标准做法**：把它挪出来，和 `__init__`、`forward` 平起平坐，第一个参数加上 `self`，并把 `dropout` 概率存成 `self.dropout_p` 供其读取。

### Q2：Dropout 在 Encoder 中究竟加在哪几处？为什么 `F.dropout` 要传 `training=self.training`？

在 Transformer Encoder（默认 `p = 0.1`）中，**Dropout 一共部署在以下 3~4 处关键位置**，各司其职防止过拟合：
1. **输入表示层（Embedding + PE 相加之后）**：防止模型死记硬背特定位置与特定词向量的固定组合；
2. **每个子层输出进入残差相加之前**（`x + self.dropout(sublayer_out)`，包括多头自注意力输出后与 FFN 降维输出后）：强迫主干残差与子层增量协同泛化；
3. **注意力权重矩阵 Softmax 之后**（`F.dropout(attn_weights, ...)`）：随机打断少数几个词之间的过度强绑定，迫使模型兼顾更丰富的上下文线索；
4. **FFN 中间高维激活函数之后**（`512 -> 2048 -> GELU -> Dropout -> 512`）：抑制 2048 维宽阔隐藏层中的神经元共适应。

> [!TIP]
> **底层数学机制（Inverted Dropout 倒置缩放）**：
> - **训练阶段（`model.train()`）**：随机将比例为 $p$ 的元素置为 `0`，同时把**保留下来的元素自动放大 $\frac{1}{1-p}$ 倍**（例如 $p=0.1$ 时乘以 $\frac{1}{0.9} \approx 1.111$），确保输出张量的数学期望总和不变；
> - **推理阶段（`model.eval()`）**：彻底关闭随机丢弃，也不再做缩放，原样直通输出。
> - **防坑提醒**：`nn.Dropout(...)` 是模块层，`model.eval()` 时会自动关闭；但 `F.dropout(...)` 是**无状态纯函数**，必须显式传入 `training=self.training`，否则推理时注意力权重仍会被随机抹零！

### Q3：为什么要用 `nn.ModuleList` 管理多个 layer（而不是普通 `list` 或 `nn.Sequential`）？

1. **给子模块“登记户口”（对比普通 Python `list`）**：
   如果用普通列表 `[EncoderLayer(...) for _ in range(6)]`，PyTorch 不会把列表里的模块登记进模型的子模块树中。这会导致 `model.parameters()` 找不到这 6 层的权重（无法反向传播更新）、`model.to(device)` 无法把它们搬到 GPU、`model.eval()` 无法切换它们的模式，`state_dict()` 也会漏掉所有层参数。而 **`nn.ModuleList`** 会把每一层正式登记到 PyTorch 户口本上，解决上述所有问题。
2. **支持多参数前向传播（对比 `nn.Sequential`）**：
   `nn.Sequential` 虽然也会自动登记户口，但它是一条“单输入单输出”的固定流水线，内部默认按 `x = module(x)` 依次传参。而我们的 `EncoderLayer.forward(x, mask)` 需要同时接收特征张量 `x` 和掩码 `mask` 两个参数，直接放进 `nn.Sequential` 会报错。因此必须使用 `nn.ModuleList` 存放各层，再在 `forward` 里通过 `for layer in self.layers: x = layer(x, mask)` 显式传递双参数。

### Q4：`mask = (input_ids != self.pad_token_id).unsqueeze(1).unsqueeze(2).float()` 为什么从 2 维变成 4 维？

这行代码把 2 维的 `(B, L)` 精确塑造成 4 维的 `(B, 1, 1, L)`，拆解为 4 步：
1. `input_ids != self.pad_token_id`：输入 `input_ids` 形状为 `(B, L)`，逐元素判断是否为有效词（非 `0`），输出 2 维布尔张量 `(B, L)`，有效词为 `True`，`<PAD>` 为 `False`。
2. `.unsqueeze(1)`：在第 1 维插入长度为 `1` 的维度，形状变为 `(B, 1, L)`，用于后续对齐多头注意力的 `num_heads` 维度。
3. `.unsqueeze(2)`：再在第 2 维插入长度为 `1` 的维度，形状变为 `(B, 1, 1, L)`，用于后续对齐注意力分数矩阵的 Query 序列长度 `L_q` 维度。
4. `.float()`：将布尔型转为浮点型（`1.0` 和 `0.0`），在 `scale_dot_product_attention` 中配合 `scores.masked_fill(mask == 0, float('-inf'))` 将填充位置的注意力分数置为负无穷，从而在 Softmax 后权重归零。

这样设计后，`(B, 1, 1, L)` 只需极小内存，就能通过 PyTorch 广播机制自动适配任意头数 `num_heads` 和任意 Query 长度 `L_q`。

### Q5：句子是如何经过 Tokenizer 和 DataLoader 变成 `input_ids` 的？

端到端模型接收的 `input_ids (B, L)` 并不是凭空出现的，它在数据预处理阶段经历了 3 步：
1. **原始文本**：一个批次里有 `B` 句长短不一的自然语言文本（例如 `"我喜欢 AI"` 和 `"Transformer 编码器非常强大"`）。
2. **Tokenizer（分词与编码）**：分词器先将每句话切分成词元（Token），再查词表把每个 Token 映射成唯一的整数 ID。此时各句长度仍不一致（如 `[101, 23, 456]` 长度为 3，另一句长度为 6）。
3. **DataLoader 与 `collate_fn`（填充对齐）**：为了把多条样本打包成一个规整的矩阵送入 GPU 并行计算，`DataLoader` 会在组装批次时取本批次最大长度 `L`（或预设最大长度），在较短句子的末尾补齐 `pad_token_id`（例如 `0`），最终堆叠成统一的二维整数张量 `input_ids (B, L)`。

### Q6：Embedding + PE 是 3 维，为什么能和 4 维 `mask` 一起进 Encoder？

因为 **3 维主干特征 `x` 和 4 维掩码 `mask` 并不是在模型入口处直接运算，而是在 `EncoderLayer` 内部“拆多头”时才完成 4 维对接**：
1. `x` 经过 `TokenEmbedding` 与 `PositionalEncoding` 后保持 3 维 `(B, L, d_model)`，直接进入 `TransformerEncoder` 的 `for` 循环，传给 `layer(x, mask)`。让主干特征保持 3 维既节省显存，又天然匹配 `Linear`、`LayerNorm` 和 `FFN` 的输入要求。
2. 当 `x` 来到 `EncoderLayer` 内部的多头自注意力阶段时，`Q`、`K`、`V` 会通过 `.view(B, L, num_heads, d_k).transpose(1, 2)` **临时从 3 维拆成 4 维 `(B, num_heads, L, d_k)`**。
3. 随后计算出的注意力分数 `scores` 形状为 4 维 `(B, num_heads, L, L)`，此时正好与 4 维 `mask (B, 1, 1, L)` 在维度数量上完全对齐，通过广播机制完成屏蔽。
4. 注意力计算完毕后，多头结果立刻拼接回 3 维 `(B, L, d_model)`，继续走残差连接、LayerNorm 和 FFN。

---

## 5. 总结与延伸思考

* **本节核心**：`EncoderLayer` 通过“多头自注意力 + Add & Norm”与“FFN + Add & Norm”实现单层特征加工；`TransformerEncoder` 则进一步整合输入嵌入、位置编码、基于 `nn.ModuleList` 的 6 层堆叠与 `final_norm`，打通了从 `input_ids (B, L)` 到上下文表示 `(B, L, d_model)` 的端到端流程。
* **延伸思考**：编码器（Encoder）的注意力可以看到**整句话的所有有效词**（双向注意力）；而在解码器（Decoder）生成文本时，为了防止模型在训练时“偷看后面的标准答案”，我们需要引入 **Causal Mask（因果掩码）**，并在解码器里增加一层 **Cross-Attention** 来对齐编码器输出。
