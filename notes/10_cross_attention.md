# 10. Multi-Head Cross-Attention（多头交叉注意力）学习笔记

> **返回导航**：[README.md](../README.md) | **配套代码**：[examples/09_crossattention.py](../examples/09_crossattention.py) | **上一篇**：[09. Causal Mask 与 Decoder 机制](./09_causal_mask.md) | **下一篇**：[11. Transformer Decoder](./11_decoder.md)

---

## 1. 前言与核心动机：连接 Encoder 与 Decoder 的桥梁

在第 09 章中，我们打通了 Decoder 的第一个核心子层 —— **Masked Multi-Head Self-Attention** (带因果掩码的多头自注意力)，它让目标序列在生成时能够回顾“已经写出的上文”，同时绝对不偷看未来的答案。

但如果 Decoder 只有自注意力，它就只能“埋头自言自语”，根本看不到 Encoder 读完的原文！在机器翻译、摘要生成等 Sequence-to-Sequence 任务中，Decoder 每生成一个目标词，都必须知道“我现在对应的原文内容是什么”。

这就是 **Multi-Head Cross-Attention** (多头交叉注意力，原论文称为 Encoder-Decoder Attention) 存在的意义：它是**连接编码器与解码器的核心桥梁**，让 Decoder 在生成每个目标 Token 时，能够动态地“回看” Encoder 输出的整句原文语义记忆，精准找到与当前词最相关的源语言信息，实现跨序列的**语义对齐** (Semantic Alignment)。

```text
           Encoder 输出 (enc_output / memory)
                形状: (B, S_src, d_model)
                     │
           ┌─────────┴─────────┐
           │ 经 W_k 投影        │ 经 W_v 投影
           ▼                   ▼
         Key (K)            Value (V)
      (记忆库索引)         (记忆库内容)
           │                   │
           └─────────┬─────────┘
                     ▼
        ┌──────────────────────────┐
        │ Multi-Head Cross-Attn    │ ◀── src_mask: (B, 1, 1, S_src)
        └────────────▲─────────────┘     (仅屏蔽原文 <PAD>)
                     │
                 Query (Q)
               (当前查询需求)
                     │ 经 W_q 投影
      Decoder 前一子层输出 (dec_hidden)
          形状: (B, S_tgt, d_model)
```

与 Self-Attention 相比，Cross-Attention 在公式计算上没有任何新发明，**唯一且最本质的区别在于 `Q`、`K`、`V` 的来源不同**：

| 对比维度 | Self-Attention (自注意力) | Cross-Attention (交叉注意力) |
| :--- | :--- | :--- |
| **`Q` 的来源** | 当前序列自身 (`x`) | **Decoder** 前一子层的隐状态 (`dec_hidden`) |
| **`K` / `V` 的来源** | 当前序列自身 (`x`) | **Encoder** 的最终输出 (`enc_output`) |
| **物理含义** | 句子内部词与词之间互相建立联系 | 用目标词的“查询需求”去原文“记忆库”中检索最相关的信息 |
| **注意力分数形状** | 正方形 `(S, S)` | **长方形** `(S_tgt, S_src)` |
| **所需掩码** | Encoder 用 `src_mask`；Decoder 用 `combined_mask` (因果 + Padding) | **仅需原文 Padding Mask** (`src_mask`)，不需要因果掩码 |

---

## 2. 矩阵表达与维度流转：长方形权重矩阵的奥秘

在 Self-Attention 中，因为 `Q` 和 `K` 来自同一句话，序列长度相等，所以注意力权重矩阵永远是正方形 `S × S`。到了 Cross-Attention 中，原文长度 `S_src` 和目标译文长度 `S_tgt` 往往是不一样的，权重矩阵就变成了一个**长方形**！

### 2.1 经典英译中实例：`5` 个中文目标位置去查 `4` 个英文源词

假设我们正在训练一个英译中模型：
- **英文源序列** (`enc_output`，长度 `S_src = 4`)：`[I, love, NLP, !]`
- **中文目标序列** (`dec_hidden`，右移一位后的 Decoder 输入，长度 `S_tgt = 5`)：`[<bos>, 我, 喜欢, NLP, !]`

忽略 Batch 维度 `B` 和多头维度 `h`，单看一个注意力头内的矩阵乘法维度变化：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{Q K^T}{\sqrt{d_k}} + M_{\text{src}}\right) V
$$

代入 `S_tgt = 5`、`S_src = 4` 以及单头维度 `d_k`：

1. **计算相似度分数** $Q K^T$：

   $$
   (5 \times d_k) \times (d_k \times 4) \longrightarrow (5 \times 4)
   $$

2. **Softmax 得到长方形注意力权重矩阵** `attn_weights`（形状 `5 × 4`，每一行之和为 `1`）：

```text
                    英文源词 K (列数 = S_src = 4)
                      I      love    NLP      !
                  ┌──────────────────────────────┐
          <bos>   │  0.80    0.10    0.05   0.05 │  → 准备预测“我”，重点看 I
中文目标     我    │  0.10    0.82    0.05   0.03 │  → 准备预测“喜欢”，重点看 love
词 Q       喜欢    │  0.03    0.12    0.80   0.05 │  → 准备预测“NLP”，重点看 NLP
(行数=5)   NLP    │  0.02    0.05    0.13   0.80 │  → 准备预测“!”，重点看 !
            !     │  0.05    0.05    0.10   0.80 │  → 准备预测 <eos>，关注句尾 !
                  └──────────────────────────────┘
```

3. **对 `V` 加权求和** `attn_weights @ V`：

   $$
   (5 \times 4) \times (4 \times d_k) \longrightarrow (5 \times d_k)
   $$

> [!IMPORTANT]
> **核心规律：输出的行数永远跟随 `Q`！**
> 无论英文原文有 `4` 个词还是 `400` 个词，中间的源序列长度 `S_src` 都会在矩阵乘法 `(S_tgt, S_src) × (S_src, d_k)` 中被消掉，最终输出的特征序列长度永远严格等于 `S_tgt`（这里就是 `5`）。也正因为输出形状 `(B, S_tgt, d_model)` 与输入 `dec_hidden` 完全一致，后续才能直接做残差连接 `dec_hidden + cross_attn_out`！

---

## 3. 代码 5 步拆解与张量维度表

配套代码：[examples/09_crossattention.py](../examples/09_crossattention.py)

下面我们把 `MultiHeadCrossAttention.forward` 的核心计算过程拆解为标准的 **5 个步骤**，并对照每一步的张量维度变化。

### 3.1 完整张量维度流转表

记 `B` 为批次大小 (`batch_size`)，`h` 为注意力头数 (`n_heads`)，`D` 为模型总维度 (`d_model`)，`d_k = D // h` 为单头维度，`S_tgt` 为目标序列长度，`S_src` 为源序列长度：

| 步骤 | 核心操作 | 关键代码 | 输出张量形状 | 维度说明 |
| :---: | :--- | :--- | :--- | :--- |
| **输入** | 接收 Decoder 隐状态与 Encoder 输出 | `dec_hidden`, `enc_output`, `src_mask` | `dec_hidden`: `(B, S_tgt, D)`<br>`enc_output`: `(B, S_src, D)`<br>`src_mask`: `(B, 1, 1, S_src)` | `Q` 来源与 `K/V` 来源分离 |
| **Step 1** | 线性投影 + 拆分多头 | `self.W_q(dec_hidden).view(...).transpose(1, 2)`<br>`self.W_k(enc_output).view(...).transpose(1, 2)`<br>`self.W_v(enc_output).view(...).transpose(1, 2)` | `Q`: `(B, h, S_tgt, d_k)`<br>`K`: `(B, h, S_src, d_k)`<br>`V`: `(B, h, S_src, d_k)` | 注意 `view` 时 `Q` 用 `S_tgt`，`K/V` 用 `S_src` |
| **Step 2** | 缩放点积计算注意力分数 | `torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)` | `scores`: `(B, h, S_tgt, S_src)` | 每个头都得到 `S_tgt × S_src` 的长方形分数矩阵 |
| **Step 3** | 应用原句 Padding Mask | `scores = scores.masked_fill(src_mask == 0, float('-inf'))` | `scores`: `(B, h, S_tgt, S_src)` | `(B, 1, 1, S_src)` 自动广播屏蔽原文 `<PAD>` 列 |
| **Step 4** | Softmax 归一化 + 加权求和 `V` | `attn_weights = torch.softmax(scores, dim=-1)`<br>`attn_output = torch.matmul(attn_weights, V)` | `attn_weights`: `(B, h, S_tgt, S_src)`<br>`attn_output`: `(B, h, S_tgt, d_k)` | 按最后一维 (`S_src`) 归一化；相乘后 `S_src` 被消去 |
| **Step 5** | 合并多头 + 输出投影 | `attn_output.transpose(1, 2).contiguous().view(B, S_tgt, D)`<br>`self.W_o(attn_output)` | `out`: `(B, S_tgt, D)` | 恢复与 `dec_hidden` 一致的形状，便于 Add & Norm |

### 3.2 关键代码逐段对照

```python
# 步骤 1：投影 Q / K / V + 拆分多头（与 Self-Attention 唯一的区别就在这里）
Q = self.W_q(dec_hidden).view(B, S_tgt, self.n_heads, self.d_k).transpose(1, 2)
K = self.W_k(enc_output).view(B, S_src, self.n_heads, self.d_k).transpose(1, 2)
V = self.W_v(enc_output).view(B, S_src, self.n_heads, self.d_k).transpose(1, 2)

# 步骤 2：计算缩放点积注意力分数 -> (B, n_heads, S_tgt, S_src)
scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)

# 步骤 3：应用源序列的 Padding 掩码（不需要因果掩码）
if src_mask is not None:
    scores = scores.masked_fill(src_mask == 0, float('-inf'))

# 步骤 4：沿 S_src 维度做 Softmax，再对 V 加权求和 -> (B, n_heads, S_tgt, d_k)
attn_weights = torch.softmax(scores, dim=-1)
attn_output = torch.matmul(attn_weights, V)

# 步骤 5：合并多头并经 W_o 投影输出 -> (B, S_tgt, D)
attn_output = attn_output.transpose(1, 2).contiguous().view(B, S_tgt, D)
return self.W_o(attn_output), attn_weights
```

> [!TIP]
> **工程细节提醒**：在步骤 3 中，`src_mask` 的形状为 `(B, 1, 1, S_src)`。当它与 `(B, h, S_tgt, S_src)` 的 `scores` 对齐广播时，第 1 维 `1` 会复制到所有 `h` 个注意力头，第 2 维 `1` 会复制到所有 `S_tgt` 个目标词——也就是说，不管当前正在生成第几个目标词，只要原文第 `j` 列是 `<PAD>`，整列都会被精准置为 $-\infty$ ，Softmax 后权重严格为 `0`。

---

## 4. 高频疑问 Q&A

在学习 Decoder 三大子层（Masked Self-Attention → Cross-Attention → FFN）的串联配合时，有三个问题极易让人困惑，下面逐一讲透。

### Q1：为什么 Decoder 第一部分需要因果掩码，而第二部分 Cross-Attention 只需要原句 Padding Mask？

先看一个中译英的**语序倒装**例子：
- 中文原文：`我 昨天 在 公园 看到 一只 狗`
- 英文译文：`I saw a dog in the park yesterday`

注意观察英文第 2 个词 `saw`：在中文原文里，对应的动词 `看到` 排在第 5 个位置，远远落在了 `昨天` 和 `在 公园` 的后面！

1. **为什么第一部分 (Masked Self-Attention) 必须加因果掩码？**
   第一部分是在**目标译文内部**做自注意力。模型生成 `I` 之后，要预测下一个词 `saw`，绝不能偷看目标答案后面的 `a dog in the park yesterday`，否则就是训练泄密。所以必须加下三角 Causal Mask，外加目标句的 Padding Mask。
2. **为什么第二部分 (Cross-Attention) 绝对不能加因果掩码，只需要原句 Padding Mask？**
   - 首先，**原文是已知的完整输入**，无论是训练还是推理，Encoder 都已经把整句中文全部读完了，原文里根本不存在“未来不能看”的禁区。
   - 其次，**跨语言语序常常大幅重排**。如果强行给 Cross-Attention 加上下三角掩码，那解码器在生成第 2 个英文词 `saw` 时，就只能看到中文前 2 个词 `我 昨天`，根本看不到排在第 5 位的 `看到`，翻译就会彻底崩溃！
   - 因此，Cross-Attention 必须允许每个目标位置自由查看**原文中的所有有效词**，只需用 `src_mask` 屏蔽掉原文末尾补齐的 `<PAD>` 即可。

### Q2：第一部分用了因果掩码后，第二部分 Cross-Attention 和第三部分 FFN 为什么不会破坏防泄密隔离？

这是一个非常敏锐的架构级问题：“第一部分好不容易靠因果掩码把未来词隔离开，后面还要经过 Cross-Attention 和 FFN，难道不会把后面位置的未来信息重新混进来吗？”

答案是：**绝对不会！因为 Cross-Attention 和 FFN 都是严格“逐行独立计算”的，目标序列的行与行之间互不交互。**

我们沿着目标序列第 `t` 行（即第 `t` 个时间步的向量 `h_t`）追踪一次前向传播：

1. **经过第一部分 Masked Self-Attention 后**：
   由于因果掩码，第 `t` 行输出 `h_t` 只融合了目标词 `0..t` 的信息，**完全不包含**目标词 `t+1, t+2, ...` 的任何信息。
2. **经过第二部分 Cross-Attention 时**：
   - 第 `t` 行的查询向量 `q_t` 只由 `h_t` 单独线性投影得到，它只去和 Encoder 的 `K`、`V`（全部来自原文，不含任何目标未来词）做点积和加权求和。
   - 第 `t` 行的输出完全不需要读取 `h_{t+1}` 或其他目标行，**目标序列的行与行之间没有任何横向信息流动**。
3. **经过第三部分 FFN (Position-wise Feed-Forward Network) 时**：
   - FFN 对张量 `(B, S_tgt, d_model)` 的最后一维独立施加两层线性变换和激活函数。
   - 第 `t` 行只变换自己的 `d_model` 维向量，同样与第 `t+1` 行毫无瓜葛。
4. **Add & Norm 呢？**
   - 残差连接是逐元素相加，LayerNorm 是沿着最后一维 `d_model` 在**单个 Token 内部**做归一化，也绝不会跨时间步混合信息。

因此，哪怕把 Decoder 堆叠 `N = 6` 层甚至 `96` 层，只要每一层的第一部分 Self-Attention 守住了因果掩码这道防线，整座 Decoder 大厦就永远严格满足“第 `t` 个位置绝不泄露未来信息”的数学保证！

### Q3：工程复用：为什么之前写的通用 `MultiHeadAttention(Q, K, V, mask)` 可以一类通吃三种注意力？

在 [examples/09_crossattention.py](../examples/09_crossattention.py) 中，为了教学清晰，我们专门写了一个 `MultiHeadCrossAttention` 类，把输入参数命名为 `dec_hidden` 和 `enc_output`。

但在真正的工程框架（例如第 04 章实现的 [examples/04_multi_head_attention.py](../examples/04_multi_head_attention.py) 或 PyTorch 官方的 `nn.MultiheadAttention`）中，**根本不需要为自注意力和交叉注意力写两个重复的类**！

回顾第 04 章 `MultiHeadAttention.forward` 的接口设计：

```python
class MultiHeadAttention(nn.Module):
    def forward(self, query, key, value, mask=None):
        B = query.size(0)
        # 使用 -1 自动推断各自的序列长度，天然兼容 S_q != S_k 的情况
        Q = self.W_q(query).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(key).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(value).view(B, -1, self.num_heads, self.d_k).transpose(1, 2)
        ...
```

只要 `forward` 同时接收 `(query, key, value, mask)` 四个参数，并且在拆分多头时允许 `query` 和 `key/value` 拥有不同的序列长度，**同一个 `MultiHeadAttention` 类就能“一类通吃” Transformer 里的全部三种注意力**：

| 注意力类型 | 所在位置 | 调用方式 | 传入的 `mask` |
| :--- | :--- | :--- | :--- |
| **1. Encoder Self-Attention** | Encoder 第 1 子层 | `mha(x, x, x, mask=src_mask)` | 原文 Padding Mask `(B, 1, 1, S_src)` |
| **2. Masked Self-Attention** | Decoder 第 1 子层 | `mha(tgt, tgt, tgt, mask=tgt_mask)` | 因果 + 目标 Padding 组合掩码 `(B, 1, S_tgt, S_tgt)` |
| **3. Cross-Attention** | Decoder 第 2 子层 | `mha(dec_hidden, enc_output, enc_output, mask=src_mask)` | 原文 Padding Mask `(B, 1, 1, S_src)` |

> [!NOTE]
> **注意区分“类复用”与“实例复用”的区别**：虽然三种注意力共用同一份 `MultiHeadAttention` **类定义**，但在组装 `DecoderLayer` 时，Masked Self-Attention 和 Cross-Attention 必须实例化成 **两个独立的对象** (例如 `self.self_attn` 和 `self.cross_attn`)，各自拥有独立的 `W_q`、`W_k`、`W_v`、`W_o` 可学习参数，不能共享权重！

---

## 5. 总结与延伸思考

- **本节核心**：
  1. **核心定位**：Multi-Head Cross-Attention 是连接 Encoder 与 Decoder 的桥梁，`Q` 来自 Decoder 的隐状态，`K` 和 `V` 来自 Encoder 的输出记忆，实现跨序列的动态语义对齐。
  2. **维度铁律**：注意力权重矩阵变为长方形 `(B, h, S_tgt, S_src)`，经过与 `V` 相乘后，源序列长度 `S_src` 被消去，输出形状严格跟随 `Q` 保持 `(B, S_tgt, d_model)`。
  3. **掩码与防泄密**：Cross-Attention 必须看全原文以支持跨语言语序重排，只需传入原句 Padding Mask；且因为 Cross-Attention 与 FFN 均为逐行独立计算，完全不会破坏第一部分因果掩码建立的防泄密隔离。
  4. **工程抽象**：只要通用 `MultiHeadAttention(Q, K, V, mask)` 支持 `Q` 与 `K/V` 长度不同，即可一类通吃 Transformer 的全部三种注意力。
- **下一节预告**：至此，原版 Transformer 架构中的每一块核心积木（Embedding、位置编码、多头注意力、掩码、Add & Norm、FFN、Encoder、Cross-Attention）都已全部手写完毕！下一章（第 11 章）我们将正式组装完整的 **`DecoderLayer`** 与 **`TransformerDecoder`**，并将其与第 08 章的 **`TransformerEncoder`** 以及输出分类头 `lm_head` 对接，跑通端到端的完整 **Transformer** 模型！
