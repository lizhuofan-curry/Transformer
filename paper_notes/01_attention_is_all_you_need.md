# 01. Attention Is All You Need（Vaswani et al., 2017）精读笔记

> **返回导航**：[paper_notes/README.md](./README.md) | [仓库主页 README](../README.md) | **下一篇**：*RoFormer (RoPE)*（计划中）

---

## 1. 一句话核心贡献（TL;DR）

**彻底抛弃 RNN 循环与 CNN 卷积，首次提出完全基于注意力机制（Self-Attention + Cross-Attention）的 Encoder-Decoder 序列建模架构——Transformer**：在机器翻译任务（WMT 2014 英德 / 英法）上不仅刷新 SOTA（英德 28.4 BLEU，英法 41.8 BLEU），还将训练算力成本压低了一个数量级。

---

## 2. 时代痛点与动机

在 2017 年之前，序列到序列（Seq2Seq）任务由 **LSTM / GRU + Attention** 主导，但循环神经网络存在两个无法靠调参根治的结构性死穴：

1. **串行依赖锁死并行计算**：第 $t$ 步的隐藏状态 $h_t$ 必须等第 $t - 1$ 步的 $h_{t-1}$ 算完才能推进，GPU 面对长序列时无法发挥矩阵并行优势，训练周期极长。
2. **长距离信息衰减**：两个相距 $L$ 个词的 Token 之间需要经过 $O(L)$ 步信息传递，信号一路衰减或爆炸；而 Transformer 中任意两个位置之间只需 **$O(1)$ 步直接建立关联**。

| 架构类型 | 每层计算复杂度 | 顺序操作数（并行度瓶颈） | 任意两词最大路径长度 |
| :--- | :---: | :---: | :---: |
| **Self-Attention** | $O(L^2 \cdot d)$ | **$O(1)$** | **$O(1)$** |
| **RNN (LSTM/GRU)** | $O(L \cdot d^2)$ | $O(L)$ | $O(L)$ |
| **Convolutional** | $O(k \cdot L \cdot d^2)$ | $O(1)$ | $O(\log_k(L))$ |

---

## 3. 核心方法与本仓库代码对照

整篇论文的架构图对应到本仓库的手写实现，每一块积木都可以严丝合缝地找到源码归属：

### 3.1 编码器与解码器主干

| 原论文模块 | 论文默认配置（Transformer Base） | 本仓库手写代码路径 |
| :--- | :--- | :--- |
| **Token Embedding + 缩放** | 共享词表 $\approx 37000$，嵌入乘以 $\sqrt{d_{\text{model}}}$ | [01_embedding.py](../examples/01_embedding.py) |
| **Sinusoidal Positional Encoding** | 正弦/余弦固定频率表，加 `Dropout(0.1)` | [02_positional_encoding.py](../examples/02_positional_encoding.py) |
| **Scaled Dot-Product Attention** | 除以 $\sqrt{d_k}$ 防 Softmax 梯度消失 | [03_self_attention.py](../examples/03_self_attention.py) |
| **Multi-Head Attention** | $h = 8$ 头，每头 $d_k = d_v = 64$ | [04_multi_head_attention.py](../examples/04_multi_head_attention.py) |
| **Position-wise FFN** | `512 → 2048 → 512`，激活函数 `ReLU` | [07_FFN.py](../examples/07_FFN.py) |
| **Add & Norm** | Post-Norm：$LayerNorm(x + Sublayer(x))$ | [06_add_Norm.py](../examples/06_add_Norm.py) |
| **Encoder 堆叠** | $N = 6$ 层，仅使用源序列 Padding Mask | [encoder.py](../src/transformer_course/encoder.py) |
| **Decoder 堆叠** | $N = 6$ 层，三子层（因果掩码自注意力 + 交叉注意力 + FFN） | [decoder.py](../src/transformer_course/decoder.py) |
| **Output Linear + Weight Tying** | 无偏置线性投影，输出层与嵌入层共享权重 | [transformer.py](../src/transformer_course/transformer.py) |

### 3.2 原论文三大核心数学公式

1. **缩放点积注意力（Scaled Dot-Product Attention）**：
   $$
   \text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}}\right) V
   $$
   除以 $\sqrt{d_k}$ 是为了把点积方差稳定在 `1` 左右，避免 $d_k$ 较大时打分过大把 Softmax 推入梯度接近 `0` 的饱和区。

2. **多头注意力（Multi-Head Attention）**：
   $$
   \text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h) W^O, \quad \text{head}_i = \text{Attention}(Q W_i^Q, K W_i^K, V W_i^V)
   $$
   将 512 维拆成 8 个 64 维子空间，允许模型在同一位置同时关注语法依存、指代关系与语义修饰等不同子空间特征。

3. **Noam 学习率调度（原论文 Section 5.3）**：
   $$
   \text{lrate} = d_{\text{model}}^{-0.5} \cdot \min\left(\text{step}^{-0.5},\ \text{step} \cdot \text{warmup\_steps}^{-1.5}\right)
   $$
   前 `warmup_steps = 4000` 步线性升温，之后按步数平方根倒数衰减；配合 `Adam(beta1=0.9, beta2=0.98, eps=1e-9)` 与 **Label Smoothing** `epsilon = 0.1` 保证深层 Post-Norm 稳定收敛。

---

## 4. 关键实验结论与消融分析（Table 3）

原论文通过系统的消融实验验证了各个超参数的敏感度：

1. **注意力头数 $h$ 的“甜点区”**：总计算量不变时，单头（$h=1, d_k=512$）效果比最优下降约 `0.9 BLEU`；但头数过多（$h=32, d_k=16$）每个头维度太窄，效果同样下降。$h=8$ 取得最佳平衡。
2. **模型规模收益显著**：从 Base（6 层，512 维，~65M 参数）扩到 Big（6 层，1024 维，16 头，213M 参数），英德翻译 BLEU 从 `27.3` 跃升至 `28.4`。
3. **正则化手段**：Dropout（残差前 `0.1`）与 **Label Smoothing（`0.1`）** 贡献极大——后者虽然让验证集困惑度（PPL）略微变差，但反而显著提升了最终翻译准确率与 BLEU 分数。
4. **正弦位置编码 vs 可学习位置编码**：在原论文测试长度内两者效果几乎打平，但正弦编码理论上具备处理超长未见序列的潜力。

---

## 5. 现代工业界落地现状（2017 → 2026）

经过近十年的演进，经典 Transformer 的“Attention + FFN + 残差 + 归一化”主干依然稳固，但几乎所有核心组件都完成了工程升级（详见各章笔记的演进对照）：

- **拓扑结构**：主流大语言模型（LLaMA / Qwen / DeepSeek）已从 Encoder-Decoder 全面收敛为 **纯 Decoder-only** 自回归统一架构。
- **位置编码**：正弦绝对编码升级为支持长度外推的 **RoPE 旋转位置编码**。
- **归一化与残差**：`Post-Norm + LayerNorm` 升级为训练极稳的 **Pre-Norm + RMSNorm**。
- **前馈网络**：`ReLU` 两层网络升级为 **SwiGLU** 门控结构或 **MoE** 稀疏混合专家。
- **注意力与显存**：标准 MHA 升级为 **GQA / MLA** 压缩 KV Cache，底层算子由 **FlashAttention** 分块加速。
- **训练工程**：Noam 调度升级为 **AdamW + Warmup & Cosine / WSD 调度 + BF16/FP8 混合精度**。
