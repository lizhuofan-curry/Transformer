# 08. Encoder Layer（编码器核心层）学习笔记

> **返回导航**：[README.md](../README.md) | **配套代码**：[src/transformer_course/encoder.py](../src/transformer_course/encoder.py) | **上一篇**：[07. Feed-Forward Network](./07_ffn.md)

---

## 1. 前言与核心动机

前面我们分别手写了词嵌入、位置编码、自注意力、多头注意力、Padding Mask、Add & Norm 和 FFN，它们就像一台机器里的各个独立零件。

**Encoder Layer（编码器层）** 的任务，就是把这些零件真正组装成一台完整运转的“**特征加工模块**”。在原始 Transformer 论文中，编码器（Encoder）正是由 `N = 6` 个完全相同的 `EncoderLayer` 像乐高积木一样串联堆叠而成的。

> [!TIP]
> **一句话直觉**：一个 `EncoderLayer` 内部只干两件大事——
> 1. **先开会交流（Multi-Head Self-Attention + Add & Norm）**：让句子里的每个词通过多头注意力互相交换上下文信息（并用 Padding Mask 屏蔽填充位）。
> 2. **再各自消化（FFN + Add & Norm）**：每个词回到自己的通道里独立做非线性加工，加深语义理解。

---

## 2. 结构拆解与数据流转

[src/transformer_course/encoder.py](../src/transformer_course/encoder.py) 实现的是原论文标准的 **Post-Norm** 结构：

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

以测试代码 `B = 4`、`L = 32`、`d_model = 512`、`num_heads = 8`、`d_ff = 2048` 为例，关键张量流转如下：

| 阶段 | 核心操作 | 张量形状变化 | 说明 |
| :--- | :--- | :--- | :--- |
| **投影与拆头** | `W_q/k/v` + `view` + `transpose` | `(4, 32, 512)` → `(4, 8, 32, 64)` | 拆成 8 个头并行计算，每个头 `d_k = 64` |
| **缩放点积注意力** | `scale_dot_product_attention` | `(4, 8, 32, 64)` → `(4, 8, 32, 64)` | 配合 `(4, 1, 1, 32)` 掩码屏蔽后 7 个 `<PAD>` 位 |
| **拼头与输出投影** | `transpose` + `contiguous` + `view` + `W_o` | `(4, 8, 32, 64)` → `(4, 32, 512)` | 融合 8 个头的语义信息，恢复 `d_model` |
| **子层 1 Add & Norm** | `norm1(x + dropout_attn(attn_output))` | `(4, 32, 512)` | 残差相加后归一化 |
| **子层 2 FFN + Add & Norm** | `norm2(x + dropout_ffn(ffn(x)))` | `(4, 32, 512)` → `(4, 32, 2048)` → `(4, 32, 512)` | 升维 4 倍再降维，输出形状与输入完全一致 |

> [!NOTE]
> **为什么 `EncoderLayer` 的输入和输出形状必须完全一致？**
> 只有保证输入、输出都是 `(B, L, d_model)`，第 1 层的输出才能无缝喂给第 2 层、第 3 层……实现任意深度的 `N` 层堆叠（同时也是残差连接 `x + sublayer_out` 能直接相加的前提）。

---

## 3. 高频工程细节 Q&A

### Q1：为什么不能在 `__init__` 里写嵌套局部函数（必须挪成类方法）？
在重构前，曾把 `def scale_dot_product_attention(...)` 缩进写在了 `def __init__` 里面再绑到 `self` 上。这种写法有两个隐患：
1. **无法序列化保存完整模型**：用 `torch.save(model, "model.pt")` 保存整个模型对象时，Python 底层的 `pickle` 只认识写在类最外层的正式方法，不认识藏在 `__init__` 里的局部函数，会直接报错 `Can't pickle local object`。
2. **每次实例化都重复创建函数对象**。

**标准做法**：把它挪出来，和 `__init__`、`forward` 平起平坐，第一个参数加上 `self`，并把 `dropout` 概率存成 `self.dropout_p` 供其读取。

### Q2：为什么函数式 `F.dropout` 要传入 `training=self.training`？
- `nn.Dropout(...)` 是一个模块层，调用 `model.eval()` 时它会自动关闭丢弃；
- 但 `F.dropout(...)` 是一个**纯函数**，它自己不知道模型现在是训练还是推理。必须显式传入 `training=self.training`，这样在推理/测试阶段（`model.eval()`）时注意力权重才不会继续被随机丢弃。

### Q3：从“单层 `EncoderLayer`”堆叠成完整 `Encoder` 时要注意什么？
- 堆叠 `N = 6` 层时，**绝对不能用普通 Python `list`**（例如 `[EncoderLayer(...) for _ in range(6)]`），因为普通列表里的层不会被 PyTorch 自动登记进 `model.parameters()`，导致权重无法更新、`.to(device)` 也无法迁移它们。
- 必须使用 **`nn.ModuleList([EncoderLayer(...) for _ in range(6)])`** 来存放多层模块。

---

## 4. 总结与延伸思考

* **本节核心**：`EncoderLayer` 通过“多头自注意力 + Add & Norm”与“FFN + Add & Norm”两个子层的组合，实现了单层完整的语义提取与特征加工，为后续多层堆叠打下基础。
* **延伸思考**：编码器（Encoder）的注意力可以看到**整句话的所有有效词**（双向注意力）；而在解码器（Decoder）生成文本时，为了防止模型在训练时“偷看后面的标准答案”，我们需要引入 **Causal Mask（因果掩码）**，并在解码器里增加一层 **Cross-Attention** 来对齐编码器输出。
