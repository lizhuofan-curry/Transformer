# 09. Causal Mask 与 Decoder 核心机制学习笔记

> **返回导航**：[README.md](../README.md) | **配套代码**：[examples/08_combined_mask.py](../examples/08_combined_mask.py) | **上一篇**：[08. Transformer Encoder](./08_encoder.md) | **下一篇**：[10. Multi-Head Cross-Attention](./10_cross_attention.md)

---

## 1. Encoder 与 Decoder 如何协同生成下一个词

在上一章我们组装了完整的 `TransformerEncoder`，它擅长“阅读理解”——用双向注意力把输入句子消化成高质量的语义特征。但在机器翻译、对话问答等生成任务中，光“读懂”还不够，还需要 **Decoder** (解码器) 把目标句子一个词一个词地“写出来”。

以中译英任务 `我 喜欢 学习` → `I like learning` 为例，Encoder 与 Decoder 的分工协作可以类比为 **查资料写作文**：

```text
原文输入: [我, 喜欢, 学习]
             │
             ▼
    ┌─────────────────────┐
    │ Transformer Encoder │  ← 双向注意力：把整句原文读透
    └──────────┬──────────┘
               │ 输出 memory (原文参考资料库)
               │ 作为 Cross-Attention 的 K 和 V
               ▼
    ┌─────────────────────┐
    │ Transformer Decoder │  ← 1. Masked Self-Attention：只看已写出的译文
    │  (Cross-Attention)  │  ← 2. Cross-Attention：用译文 Q 去查原文 K/V
    └──────────┬──────────┘
               │ 预测下一个词的概率分布
               ▼
逐词自回归生成: <BOS> → I → like → learning → <EOS>
```

### 1.1 三个核心协作环节

1. **Encoder 提供原文参考资料库**：Encoder 只需要运行一次，就会把 `我 喜欢 学习` 编码成上下文特征张量 `memory`（形状为 `(B, S_src, d_model)`）。它相当于一份信息完备的双语参考资料，在整个翻译过程中随时供 Decoder 查阅。
2. **Cross-Attention 架起跨语言桥梁**：在 Decoder 内部，除了关注“已经写出的译文”的 Masked Self-Attention 之外，还有一层 **Cross-Attention** (交叉注意力)。这里由 Decoder 产生查询向量 `Q`（代表“我现在想翻译下一个词，需要什么信息？”），而键 `K` 和值 `V` 则直接来自 Encoder 的输出 `memory`。
3. **自回归 (Autoregressive) 一步步生成**：推理阶段，Decoder 从起始符 `<BOS>` 开始，每次只预测 1 个词，然后把新生成的词拼接到已有输入末尾，再次送入 Decoder 预测下一个词，直到吐出结束符 `<EOS>` 为止：
   - 第 1 步：输入 `<BOS>`，结合原文 `memory` → 预测 `I`
   - 第 2 步：输入 `<BOS> I`，结合原文 `memory` → 预测 `like`
   - 第 3 步：输入 `<BOS> I like`，结合原文 `memory` → 预测 `learning`
   - 第 4 步：输入 `<BOS> I like learning`，结合原文 `memory` → 预测 `<EOS>`（生成终止）

### 1.2 延伸对比：现代 Decoder-Only 大模型为什么能省掉 Encoder？

原版 Transformer 是为机器翻译设计的 **Encoder-Decoder** 架构，而今天的 GPT、LLaMA、DeepSeek 等主流大语言模型几乎清一色采用 **Decoder-Only** 架构（去掉了 Encoder 和 Cross-Attention）。原因主要有三点：

| 对比维度 | Encoder-Decoder (如原版 Transformer / T5) | Decoder-Only (如 GPT / LLaMA / DeepSeek) |
| :--- | :--- | :--- |
| **输入组织方式** | 原文进 Encoder，译文进 Decoder，双通道分离 | 把 Prompt (原文/问题) 与续写内容拼成同一条序列 |
| **信息交互方式** | Encoder 双向阅读，Decoder 通过 Cross-Attention 查原文 | 全部统一用带 Causal Mask 的 Self-Attention 完成 |
| **架构与扩展性** | 需要维护两套独立参数，任务形式偏固定 | 所有任务统一成“续写下一个词”，更简洁且更容易 Scaling |

> [!TIP]
> **核心直觉**：在 Decoder-Only 模型里，当你输入 `把“我喜欢学习”翻译成英文：` 这段 Prompt 时，虽然有 Causal Mask，但 Prompt 最后一个词已经能看到前面所有 Prompt 词的完整信息；模型在生成 `I` 时，自然也能通过 Self-Attention 回头关注整个 Prompt。因此，单靠 Decoder 就能把“理解问题”和“生成答案”统一到同一套计算范式中。

---

## 2. 训练 vs 推理核心机制（高频 Q&A 沉淀）

理解 Decoder 最容易混淆的地方在于：**推理时明明是一个词一个词串行生成的，为什么训练时却能整句话并行计算？** 下面通过 5 个高频核心问题彻底打通训练与推理的底层差异。

### Q1：什么是 Teacher Forcing 与右移一位 (Shifted Right)？

训练阶段，我们手里已经有完整的标准答案 `<BOS> I like learning <EOS>`。我们不会等模型自己一个个猜，而是直接把**标准答案**喂给 Decoder 当输入——这种“不管学生前面会不会做，老师都直接把标准上一步喂给它，只考它下一步”的训练策略，就叫 **Teacher Forcing** (教师强制)。

但这里有一个致命陷阱：如果你把完整句子原封不动地既当输入又当标签，模型只需要学会“把输入直接原样抄到输出”，就能把 Loss 降到 0，彻底退化成一个毫无用处的**复读机**。

因此，必须对目标序列做 **右移一位** (Shifted Right) 切分：

| 时间步位置 `t` | 不右移（变复读机：输入 = 标签） | 右移一位（逼模型猜下一个词） |
| :---: | :--- | :--- |
| `t = 0` | 输入 `I` → 预测 `I` (直接抄) | 输入 `<BOS>` → 预测 `I` |
| `t = 1` | 输入 `like` → 预测 `like` (直接抄) | 输入 `I` → 预测 `like` |
| `t = 2` | 输入 `like` → 预测 `like` (直接抄) | 输入 `like` → 预测 `learning` |
| `t = 3` | 输入 `learning` → 预测 `learning` (直接抄) | 输入 `learning` → 预测 `<EOS>` |

在 PyTorch 代码中，右移一位本质上就是极其干净的**两行切片**：

```python
# full 形状为 (B, L)，例如 [<BOS>, I, like, learning, <EOS>]
decoder_input = full[:, :-1]   # 去掉最后一个词：[<BOS>, I, like, learning]
target_label  = full[:, 1:]    # 去掉第一个词：[I, like, learning, <EOS>]
# 若为一维单句序列 full，则是 full[:-1] 与 full[1:]
```

搭配后面要讲的 **Causal Mask**，位置 `t` 只能看到 `0..t` 的输入词，却被要求去预测 `t + 1` 的目标词，模型既没法直接抄当前输入，也没法偷看后面的答案，只能老老实实学习语言规律。

> [!WARNING]
> **Teacher Forcing 的固有短板：曝光偏差（Exposure Bias）**
> Teacher Forcing 让训练又快又稳，但也埋下了一个训练与推理的不一致隐患：
> - **训练时**：模型每一步读到的上文**永远是 100% 正确的标准答案（Ground Truth）**，从未见识过“自己写错词之后该怎么圆回来”；
> - **推理时**：没有老师喂标准答案了，模型只能拿**自己上一步生成的词**接着往下写，一旦中间某一步选偏了一个词，偏差就可能像滚雪球一样步步放大。
> - **缓解思路**：早期序列模型提出过 **Scheduled Sampling**（训练后期按一定概率把真实词替换成模型自己的预测词）；现代大语言模型则主要在后训练阶段通过 **DPO / RLHF / GRPO** 等在模型自采样轨迹上做偏好与强化学习优化来彻底弥合这一差距。

### Q2：为什么训练时不能拿模型自己的输出往下接，再算 Loss？

初学时常会有疑问：“推理时模型都是拿自己上一轮的输出往下接的，训练时为什么不也这么干，让训练和推理保持完全一致？”

如果预训练 / 监督微调阶段强行用模型自己的输出往下接，会立刻引发两大灾难：

1. **连环错题灾难 (误差累积)**：训练初期模型参数是随机的，第 1 步大概率把 `I` 猜成 `apple`。如果你把错误的 `apple` 喂给第 2 步，却要求模型根据 `apple` 预测标准答案 `like`，这就相当于老师拿着一道前提已经完全算错的中间步骤，硬逼学生推出正确答案——梯度信号会彻底混乱，模型极难收敛。
2. **彻底丧失 GPU 并行能力**：必须等第 1 个词算完、采样出来，才能算第 2 个词，长度为 `L` 的句子被迫串行跑 `L` 趟前向传播，训练速度直接慢上百倍。

> [!NOTE]
> **延伸预告**：既然预训练和 SFT 都用 Teacher Forcing 逐词算 Loss，那什么时候才会让模型自己一口气生成整句话再统一打分？答案是后训练阶段的强化学习对齐，例如 **RLHF** (PPO) 和 **GRPO**。在那些阶段，模型已经具备了基本的语言生成能力，我们可以让它完整采样出多条回答，再由奖励模型或规则对整句结果统一打分并优化策略。

### Q3：GPU 并行计算时，Loss 是在什么时候更新权重的？

用 Teacher Forcing 加上 Causal Mask 后，Decoder 可以在**一次前向传播**里，同时算出当前 Batch 内所有样本、所有时间步位置的预测 logits（形状 `(B, L, vocab_size)`）。

那么，每个位置都算出了一个预测结果，模型是“算完第 1 个词更新一次权重，再算第 2 个词更新一次权重”吗？**绝对不是！**

标准流程是：
1. 一次性并行算出整批 `(B, L)` 个位置的 logits。
2. 将所有非 `<PAD>` 有效位置的交叉熵损失 (Cross-Entropy Loss) **求和并取平均**，得到当前 Batch 唯一的标量 `loss`。
3. 调用一次 `loss.backward()` 累积整批梯度，再调用一次 `optimizer.step()` —— **整批所有位置并行算完求平均 Loss 后，只更新 1 次权重**。

### Q4：KV Cache 什么时候用？什么是 Prefill 与 Decode？

**KV Cache** (键值缓存) 是大模型推理加速的核心技术，但要牢记它的使用边界：

- **训练阶段：不用 KV Cache**。因为训练时有完整的 `decoder_input`，整句话的所有 Token 是一次性并行输入、一次性算出所有 `Q`、`K`、`V` 并完成注意力计算的，不存在“下一轮重复计算历史 Token”的问题。
- **推理阶段：必须用 KV Cache**。因为推理是逐词串行生成的。如果不缓存历史结果，生成第 100 个词时，前面 99 个词的 `K` 和 `V` 向量会被白白重新计算第 100 遍；开启 KV Cache 后，历史词的 `K`、`V` 会常驻显存，每生成 1 个新词只需计算这 1 个新词的 `q`、`k`、`v`，把新的 `k`、`v` 追加到缓存末尾，再让 `q` 去和整个缓存做注意力即可。

这也引出了现代大模型推理引擎（如 vLLM、SGLang）中著名的**两阶段划分**：

| 推理阶段 | 英文名 | 计算特点 | KV Cache 行为 | 硬件瓶颈 |
| :--- | :--- | :--- | :--- | :--- |
| **预填充阶段** | **Prefill** | 把用户输入的整段 Prompt 一次性并行送入模型，吐出第 1 个生成词 | 并行计算并**填满** Prompt 对应的初始 KV Cache | 计算密集型 (Compute-bound) |
| **解码阶段** | **Decode** | 每次只送入刚生成的 1 个新 Token，串行吐出下一个词，直到 `<EOS>` | 读取历史 KV Cache，并将当前新词的 `k`、`v` **增量追加**进去 | 显存带宽密集型 (Memory-bound) |

### Q5：Embedding 权重共享 (Weight Tying) 是什么？

在前面学习 `TransformerEncoder` 时，我们从未提过权重共享；但一进入 Decoder 与完整 Transformer，**Weight Tying** (权重共享) 就会频繁出现。

为什么学 Encoder 时没提？因为 Encoder 只负责把 `input_ids` 映射成向量（只有“入口”查表），不需要把隐状态再映射回词表去预测下一个词（没有“出口”分类头）。

而在完整的 Encoder-Decoder Transformer 中，一共有 **3 处** 形状同为 `(vocab_size, d_model)` 的巨大权重矩阵：
1. **Encoder Input Embedding**：把源语言 Token ID 查表映射为 `d_model` 维向量。
2. **Decoder Input Embedding**：把目标语言 Token ID 查表映射为 `d_model` 维向量。
3. **输出端线性分类头 `lm_head`** (`nn.Linear(d_model, vocab_size, bias=False)`)：PyTorch 内部存储的权重矩阵形状恰好也是 `(vocab_size, d_model)`，前向计算时通过 $ x W^T $ 将 `d_model` 维向量投影回 `vocab_size` 维 logits。

如果词表大小 `vocab_size = 50000`、`d_model = 512`，仅一张表就有约 2560 万参数，3 张表就是 7680 万参数。原版论文（以及后续的 GPT-2、LLaMA 等诸多模型）指出：输入 Embedding 是 **从词 ID 到语义向量**，输出 `lm_head` 是 **从语义向量找最相似的词 ID**，两者在几何空间上互为逆过程，完全可以共享同一块权重内存。

在 PyTorch 中，实现权重共享只需要 **1 行代码**：

```python
# Decoder-Only 模型：共享输入 Embedding 与输出 lm_head 权重
self.lm_head.weight = self.token_embedding.weight

# 完整 Encoder-Decoder 模型（共享词表时）：三处共享同一份权重
self.decoder_embedding.weight = self.encoder_embedding.weight
self.lm_head.weight = self.decoder_embedding.weight
```

这样做不仅能立省数千万参数和大量显存，还能让“低频词”在输入端和输出端共用梯度更新，起到显著的正则化与加速收敛效果。

---

## 3. Causal Mask 公式拆解与组合掩码实现

配套代码：[examples/08_combined_mask.py](../examples/08_combined_mask.py)

为了让 Decoder 在并行训练时“绝对不能偷看未来词”，同时还要兼容批次内不同句子长度带来的 `<PAD>` 填充位，我们需要把 **Causal Mask** (因果掩码) 和 **Padding Mask** (填充掩码) 合并使用。

### 3.1 为什么概念上说 `1 = 可见, 0 = 遮蔽`，论文公式里却是 `0 = 可见, -∞ = 遮蔽`？

这是新手阅读论文和对照代码时最常见的困惑之一。先看带掩码的缩放点积注意力公式：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}} + M\right)V
$$

其中掩码矩阵 `M` 的元素定义为：

$$
M_{i,j} =
\begin{cases}
0, & i \ge j \quad (\text{过去与当前自己：可见}) \\
-\infty, & i < j \quad (\text{未来位置：遮蔽})
\end{cases}
$$

两种表示其实**完全等价**，只是分别站在“数学公式表达”与“代码工程实现”两个视角：

| 视角 | 实现方式 | 可见位置取值 | 遮蔽位置取值 | 优势说明 |
| :--- | :--- | :---: | :---: | :--- |
| **数学公式视角** | **加法掩码 (`scores + M`)** | `0` | $-\infty$ | 加 `0` 不改变原始分数，加 $-\infty$ 后经 Softmax 变为 $ e^{-\infty} = 0 $ ，公式写起来最简洁 |
| **PyTorch 工程视角** | **替换掩码 (`masked_fill`)** | `True` (或 `1`) | `False` (或 `0`) | 布尔掩码可以直接用按位与 `&` 优雅地合并多种掩码，进 Softmax 前再用 `scores.masked_fill(mask == 0, float('-inf'))` 替换 |

### 3.2 `i >= j` vs `i < j` 的 3×3 矩阵加法演示

假设目标序列长度为 3（`I`, `like`, `learning`），行索引 `i` 表示当前正在做预测的 Query 词，列索引 `j` 表示被关注的 Key 词。

**1. 原始缩放注意力分数矩阵** $ S = \frac{QK^T}{\sqrt{d_k}} $ （假设算出的数值如下）：

$$
S =
\begin{bmatrix}
2.0 & 1.5 & 0.5 \\
1.0 & 2.5 & 1.2 \\
0.8 & 1.8 & 3.0
\end{bmatrix}
$$

**2. 因果加法掩码矩阵 `M`** （下三角含对角线 `i >= j` 为 `0`，严格上三角 `i < j` 为 $-\infty$ ）：

$$
M =
\begin{bmatrix}
0 & -\infty & -\infty \\
0 & 0 & -\infty \\
0 & 0 & 0
\end{bmatrix}
$$

**3. 矩阵相加** $ S + M $ ：

$$
S + M =
\begin{bmatrix}
2.0 & -\infty & -\infty \\
1.0 & 2.5 & -\infty \\
0.8 & 1.8 & 3.0
\end{bmatrix}
$$

**4. 按行做 Softmax 后得到最终注意力权重**：

$$
\text{softmax}(S + M) \approx
\begin{bmatrix}
1.00 & 0.00 & 0.00 \\
0.18 & 0.82 & 0.00 \\
0.08 & 0.21 & 0.71
\end{bmatrix}
$$

可以看到：
- 第 0 行 (`I`) 的注意力权重全集中在自己身上 (`1.00`)，对未来的 `like` 和 `learning` 权重严格为 `0.00`。
- 第 1 行 (`like`) 只能看到 `I` 和 `like`，对未来的 `learning` 权重严格为 `0.00`。
- 第 2 行 (`learning`) 可以看到前面所有词以及自己。

### 3.3 `create_combined_mask` 源码与广播合并拆解

在真实训练的 Batch 中，目标序列不仅需要满足**因果约束**，还需要屏蔽较短句子末尾补齐的 `<PAD>`。我们在 [examples/08_combined_mask.py](../examples/08_combined_mask.py) 中实现了 `create_combined_mask`：

```python
def create_combined_mask(seq_len, pad_mask):
    # 步骤 1：生成下三角因果掩码，形状 (seq_len, seq_len)
    causal_mask = torch.tril(
        torch.ones(seq_len, seq_len, dtype=torch.bool, device=pad_mask.device)
    )

    # 步骤 2：将 (B, seq_len) 扩展为 (B, 1, 1, seq_len)
    pad_mask = pad_mask.bool().unsqueeze(1).unsqueeze(2)

    # 步骤 3：因果掩码显式扩展为 (1, 1, seq_len, seq_len)，再与 pad_mask 做逻辑与
    combined_mask = causal_mask.unsqueeze(0).unsqueeze(0) & pad_mask

    return combined_mask
```

#### 广播合并过程拆解

两个 4 维布尔张量做按位与 `&` 时，PyTorch 会沿着长度为 `1` 的维度自动广播对齐：

```text
causal_mask : (1, 1, seq_len, seq_len)   ← 所有样本、所有注意力头共享同一个下三角规则
    &
pad_mask    : (B, 1,       1, seq_len)   ← 每个样本各自记录哪些 Key 列是 <PAD>
──────────────────────────────────────
combined    : (B, 1, seq_len, seq_len)   ← 同时满足“不是未来词”且“不是 <PAD>”才为 True
```

输出形状 `(B, 1, seq_len, seq_len)` 中的第 1 维是 `1`，传入多头注意力后会自动广播到所有 `num_heads` 个注意力头，直接匹配 `(B, num_heads, seq_len, seq_len)` 的分数矩阵。

#### 3 个容易踩坑的工程要点

1. **`device=pad_mask.device`** (防跨设备崩溃)：`torch.ones(...)` 默认在 CPU 上创建张量。如果模型已经 `.to('cuda')` 或 `.to('mps')`，`pad_mask` 在 GPU 上而新生成的 `causal_mask` 在 CPU 上，做 `&` 运算时会直接抛出 `RuntimeError: Expected all tensors to be on the same device`。显式绑定 `device=pad_mask.device` 即可彻底规避。
2. **`pad_mask.bool()`** (防数据类型报错)：上游 DataLoader 或其他模块传入的 `pad_mask` 有可能是 `torch.int64` (`0/1`) 或 `torch.float32` (`0.0/1.0`)。PyTorch 不允许 `bool` 张量与 `float` 张量直接做按位与 `&`，先调用 `.bool()` 统一转为布尔型可以确保接口鲁棒。
3. **显式两次 `unsqueeze(0)`** (避免维度歧义)：虽然 PyTorch 隐式广播允许 `(seq_len, seq_len) & (B, 1, 1, seq_len)` 直接对齐末尾两维，但在阅读复杂的多头注意力代码时，隐式补维非常容易让人迷失。显式写成 `causal_mask.unsqueeze(0).unsqueeze(0)`，把形状清晰标明为 `(1, 1, seq_len, seq_len)`，一眼就能看出它与 `(B, 1, 1, seq_len)` 是一一对齐的 4 维广播。

---

## 4. 总结与延伸思考

- **本节核心**：
  1. **协同机制**：Encoder 一次性产出原文 `memory`，Decoder 通过 Masked Self-Attention 回顾已生成内容、通过 Cross-Attention 查阅原文，以自回归方式逐词生成；现代 Decoder-Only 大模型将 Prompt 与续写统一进单序列，省去了独立的 Encoder。
  2. **训练与推理差异**：训练靠 **Teacher Forcing + 右移一位 + Causal Mask** 实现整批 GPU 并行，算完平均 Loss 后统一更新 1 次权重；推理则分为 **Prefill** 和 **Decode** 两阶段，依赖 **KV Cache** 消除历史词的重复计算；输入 Embedding 与输出 `lm_head` 可通过 **Weight Tying** 一行代码共享权重。
  3. **组合掩码工程实现**：理解了数学加法掩码 (`0 / -∞`) 与工程替换掩码 (`True / False`) 的等价性，并通过 `(1, 1, seq_len, seq_len) & (B, 1, 1, seq_len)` 优雅合并了因果约束与 Padding 约束。
- **下一节预告**：现在我们已经齐备了 Decoder 所需的全部关键概念和掩码工具。下一章我们将把 **Masked Multi-Head Self-Attention**、**Cross-Attention**、**FFN** 与 **Add & Norm** 正式组装成完整的 `DecoderLayer` 与 `TransformerDecoder`，再与第 08 章的 `TransformerEncoder` 对接，拼装出端到端的完整 **Transformer** 模型！
