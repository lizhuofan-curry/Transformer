<div align="center">

[← 返回论文精读索引](./README.md) | [仓库首页](../README.md) | [下一篇：RoFormer (RoPE) →](./02_roformer_rope.md)

</div>

# 01. *Attention Is All You Need*（论文精读与源码对照）

**Attention Is All You Need**
Ashish Vaswani et al. | [arXiv 1706.03762](https://arxiv.org/pdf/1706.03762) | [官方 TensorFlow 实现](https://github.com/tensorflow/tensor2tensor) | NeurIPS 2017 | Google Brain & Google Research

> **延伸学习与参考资料**
>
> - **本仓库配套实现与笔记**：[00~15 全套手写笔记](../README.md) · [完整 Transformer 源码](../src/transformer_course/transformer.py) · [训练闭环脚本](../examples/11_train_transformer.py)
> - **代码与逐行注释**：[The Annotated Transformer (Harvard NLP)](https://nlp.seas.harvard.edu/annotated-transformer/)
> - **视频精读与动画直觉**：[李沐 · Transformer 论文逐段精读](https://www.bilibili.com/video/BV1pu411o7BE/) · [3Blue1Brown · 直观解释注意力机制](https://www.bilibili.com/video/BV1TZ421j7Ke/)
> - **交互式可视化**：[TRANSFORMER EXPLAINER](https://poloclub.github.io/transformer-explainer/)（以 GPT-2 Decoder-Only 展示自注意力与 Temperature 采样过程）

---

## 目录

- [TL;DR（一句话精华）](#tldr一句话精华)
- [一、时代痛点：为什么必须抛弃 RNN 与 CNN？](#一时代痛点为什么必须抛弃-rnn-与-cnn)
  - [Table 1 深度拆解与 3 个核心 Q&A](#table-1-深度拆解与-3-个核心-qa)
- [二、整体架构与数据流（Figure 1 原图精析）](#二整体架构与数据流figure-1-原图精析)
- [三、核心组件深挖与本仓库源码对照](#三核心组件深挖与本仓库源码对照)
  - [3.1 Scaled Dot-Product Attention（缩放点积注意力）](#31-scaled-dot-product-attention缩放点积注意力)
  - [3.2 Multi-Head Attention（多头注意力）](#32-multi-head-attention多头注意力)
  - [3.3 Position-wise FFN 与 Add & Norm](#33-position-wise-ffn-与-add--norm)
  - [3.4 正余弦位置编码（Positional Encoding）](#34-正余弦位置编码positional-encoding)
- [四、训练工程细节与关键 Q&A](#四训练工程细节与关键-qa)
- [五、实验结果与消融实验解析（Table 2 & Table 3）](#五实验结果与消融实验解析table-2--table-3)
- [六、从 2017 到现代大模型（2026）的演进清单](#六从-2017-到现代大模型2026的演进清单)

---

## TL;DR（一句话精华）

2017 年之前，序列建模（机器翻译、语言模型）几乎被 **RNN / LSTM** 和 **CNN** 统治；本文首次提出完全基于 **Self-Attention（自注意力）**、彻底抛弃循环与卷积结构的 **Transformer** 架构，不仅支持所有词元一步并行计算、将任意两词之间的信号路径长度压缩到 $O(1)$ ，还在 WMT 2014 英德（`28.4` BLEU）和英法（`41.8` BLEU）翻译任务上以不到前人四分之一的训练算力刷新 SOTA，成为整个现代大语言模型时代的架构基石。

---

## 一、时代痛点：为什么必须抛弃 RNN 与 CNN？

在 Transformer 出现之前，主流序列转导（Sequence Transduction）模型面临两个结构性死结：

1. **RNN / LSTM 无法跨时间步并行**：隐藏状态 $h_t$ 严格依赖前一时刻的 $h_{t-1}$ ，必须按 $t = 1, 2, \dots, n$ 串行计算。序列越长，GPU 的海量并行算力越闲置，显存和训练时间被严重拖慢；同时长程记忆在逐步递推中极易发生衰减或梯度消失。
2. **CNN 感受野受限**：虽然卷积可以并行计算，但单层卷积只能覆盖卷积核大小 `k` 的局部窗口。想让相距 `n` 的首尾两个词建立联系，需要堆叠 $O(\log_k n)$ 层（空洞卷积）甚至 $O(n / k)$ 层（普通卷积）。

为此，作者在论文第 4 节专门用 **Table 1** 从三个维度正面对比了 Self-Attention、Recurrent（RNN）和 Convolutional（CNN）三种层类型：

<div align="center">
  <img src="./assets/01_attention_is_all_you_need/table1_complexity.png" alt="Table 1: Maximum path lengths, per-layer complexity and minimum number of sequential operations" width="85%" />
</div>

### Table 1 深度拆解与 3 个核心 Q&A

#### Q1：自注意力每层的计算复杂度 $O(n^2 \cdot d)$ 是怎么算出来的？

假设输入序列长度为 `n` ，每个词元的表示维度为 `d` （即矩阵形状为 `[n, d]`）：

1. 计算注意力打分矩阵 $Q K^T$ ：形状为 `[n, d] × [d, n] -> [n, n]` ，共执行 $n \times n \times d = n^2 d$ 次乘加运算，复杂度为 $O(n^2 \cdot d)$ 。
2. 对打分矩阵按行做 `Softmax` ：共 $n \times n$ 个元素，复杂度为 $O(n^2)$ （低阶项忽略）。
3. 注意力权重矩阵乘以 `V` ：形状为 `[n, n] × [n, d] -> [n, d]` ，同样需要 $n^2 d$ 次乘加，复杂度为 $O(n^2 \cdot d)$ 。

因此自注意力每层总复杂度为 $O(n^2 \cdot d)$ 。对比 RNN 每步矩阵乘法 $[d, d] \times [d, 1]$ 重复 `n` 步得到的 $O(n \cdot d^2)$ ：在常规句子长度（例如 $n < 512$ 而 $d = 512$ 或更大）时，Self-Attention 不仅能并行，总计算量也比 RNN 更小；**但它把复杂度从与 `n` 线性变成与 `n` 平方相关**——这也正是后续 *FlashAttention* 和长上下文优化要重点攻克的瓶颈。

#### Q2：什么是顺序操作次数（Sequential Operations）？

它衡量 **“必须等上一步算完才能算下一步”的串行步骤数**，直接决定了模型能否吃满 GPU 并行度：
- **RNN**：第 `t` 步必须等第 `t-1` 步输出 $h_{t-1}$ ，因此需要 $O(n)$ 次串行操作。
- **Self-Attention**：所有位置之间的相关性 $QK^T$ 可以通过一次大型矩阵乘法同时算出，顺序操作次数仅为 $O(1)$ 。

#### Q3：什么是最大路径长度（Maximum Path Length）？为什么它越短越好？

它表示序列中任意两个位置（比如第 1 个词和第 `n` 个词）之间在前向传播与反向传播时信号需要经过的边数：
- 路径越短，远距离依赖关系越容易被梯度信号直接捕捉，不易发生信息稀释。
- RNN 中第 1 个词传到第 `n` 个词要走 `n` 步（ $O(n)$ ）；CNN 靠树状叠加走 $O(\log_k n)$ 步；而 Self-Attention 中任意两个词之间**直连互通**，路径长度恒为 $O(1)$ 。

---

## 二、整体架构与数据流（Figure 1 原图精析）

<div align="center">
  <img src="./assets/01_attention_is_all_you_need/fig1_architecture.png" alt="Figure 1: The Transformer - model architecture" width="58%" />
</div>

对照原论文 Figure 1，Transformer 遵循经典的 **Encoder-Decoder（编码器-解码器）** 结构，Base 版配置为层数 $N = 6$ 、隐藏维度 $d_{\text{model}} = 512$ ：

1. **输入端（底部）**：
   - 源序列与目标序列分别经过 `Input / Output Embedding` 将离散 token ID 映射为 $d_{\text{model}}$ 维向量，并乘以 $\sqrt{d_{\text{model}}}$ 进行尺度放大（使嵌入向量的数值量级与位置编码匹配，详见 [01_embedding.md](../notes/01_embedding.md)）。
   - 加上同维度的正余弦 `Positional Encoding` ，注入词序信息。
2. **Encoder（左半部分，堆叠 $N = 6$ 层）**：
   - 每层包含 2 个子层：**Multi-Head Self-Attention** + **Position-wise Feed-Forward Network**。
   - 每个子层外侧都包了一层 **残差连接 + 层归一化（Add & Norm）**，即 $\text{LayerNorm}(x + \text{Sublayer}(x))$ 。
3. **Decoder（右半部分，堆叠 $N = 6$ 层）**：
   - 目标输入在训练时右移一位（`Outputs (shifted right)`，即首位拼接 `<BOS>`），以便用前 `t-1` 个真值词预测第 `t` 个词。
   - 每层包含 3 个子层：
     1. **Masked Multi-Head Self-Attention**：通过下三角因果掩码屏蔽未来词元，防止信息泄露；
     2. **Cross Multi-Head Attention**：`Q` 来自 Decoder 上一层，`K` 和 `V` 来自 Encoder 最终输出，实现源语言与目标语言的对齐融合；
     3. **Position-wise Feed-Forward Network**。
4. **输出端（顶部）**：
   - 经过 `Linear` 投影到词表大小 `vocab_size` ，再经 `Softmax` 输出下一词的概率分布。
   - 论文在 3.4 节指出：**Encoder Embedding、Decoder Embedding 与最后的 Linear 投影层三者共享同一份权重矩阵（Weight Tying）**，在本仓库 `d_model=512, vocab_size=30000` 的配置下可直接省下 `15,360,000` 个参数。

> **本仓库完整组装源码**：见 [src/transformer_course/transformer.py](../src/transformer_course/transformer.py) 与 [15_full_transformer.md](../notes/15_full_transformer.md) 。

---

## 三、核心组件深挖与本仓库源码对照

<div align="center">
  <img src="./assets/01_attention_is_all_you_need/fig2_attention.png" alt="Figure 2: Scaled Dot-Product Attention and Multi-Head Attention" width="80%" />
</div>

### 3.1 Scaled Dot-Product Attention（缩放点积注意力）

原论文核心公式：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

- **为什么一定要除以 $\sqrt{d_k}$ ？**
  论文脚注 4 给出了极其简洁的统计学证明：假设 `q` 和 `k` 的各个分量相互独立，且均值为 `0`、方差为 `1` ，那么它们的点积 $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ 均值为 `0` ，**方差为 $d_k$** 。当 $d_k$ 较大时，点积数值会剧烈波动并出现极大绝对值，把 `Softmax` 推入斜率几乎为 `0` 的饱和区，导致梯度消失。除以 $\sqrt{d_k}$ 后，点积方差被拉回 `1` ，梯度得以稳定传播。
- **Mask 机制的工程实现**：
  在 `Softmax` 之前，把需要屏蔽的位置（Padding 填充位或 Decoder 未来位置）的打分置为极大负数（如 `-1e9` 或 `-inf` ），经过 $e^x$ 后对应概率严格趋近于 `0` 。

> **本仓库源码对照**：[examples/03_self_attention.py](../examples/03_self_attention.py) 中的 `scaled_dot_product_attention` 函数，以及 [03_self_attention.md](../notes/03_self_attention.md) 。

### 3.2 Multi-Head Attention（多头注意力）

与其只做一次 $d_{\text{model}} = 512$ 维的注意力，论文将 `Q, K, V` 分别用 $h = 8$ 组不同的线性投影映射到 $d_k = d_v = d_{\text{model}} / h = 64$ 维子空间，并行计算 8 次注意力后再拼接并经过 $W^O$ 融合：

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O, \quad \text{where } \text{head}_i = \text{Attention}(QW_i^Q, KW_i^K, VW_i^V)
$$

- **核心收益**：单个头只能被一组 Softmax 权重主导；多头让模型可以在不同子空间里同时关注多种关系（如：有的头关注主谓语法搭配，有的头关注代词指代，有的头关注局部词序）。而且由于每个头的维度降为 $d_{\text{model}} / h$ ，**总计算量与单头全维度基本持平**。

> **本仓库源码对照**：[examples/04_multi_head_attention.py](../examples/04_multi_head_attention.py) 中的 `MultiHeadAttention` 类（利用 `view + transpose(1, 2)` 一次矩阵乘法并行算出全部 `h` 个头），详见 [04_multi_head_attention.md](../notes/04_multi_head_attention.md) 。

### 3.3 Position-wise FFN 与 Add & Norm

- **Position-wise FFN**：对每个词元独立执行相同的两层线性变换与 ReLU 激活（ $512 \to 2048 \to 512$ ）：

$$
\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2
$$

  如果把 Self-Attention 看作“跨词元的信息搬运与聚合”，那么 FFN 就是“词元内部的特征提纯与非线性记忆库”（中间层放大 4 倍以提供充足的表达容量）。对照源码：[examples/07_FFN.py](../examples/07_FFN.py) 与 [07_ffn.md](../notes/07_ffn.md) 。
- **Add & Norm**：原论文采用 **Post-Norm** 写法 $\text{LayerNorm}(x + \text{Sublayer}(x))$ 。
  - **Add（残差连接）**：提供一条恒等映射的“梯度高速公路”，保证反向传播时梯度可以直接绕过深层子网络传回浅层。
  - **LayerNorm vs BatchNorm**：NLP 句子长度不一且批次内不同样本词义跨度大，沿特征维度（`last_dim`）做归一化比沿 Batch 维度更稳定，且推理时无需依赖全局统计量。对照源码：[examples/06_add_Norm.py](../examples/06_add_Norm.py) 与 [06_add_norm.md](../notes/06_add_norm.md) 。

### 3.4 正余弦位置编码（Positional Encoding）

由于自注意力本身具有置换不变性（打乱输入词序输出也只是跟着打乱），必须显式注入位置信息：

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right), \qquad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i / d_{\text{model}}}}\right)
$$

- **精妙之处**：波长从 $2\pi$ 到 $10000 \cdot 2\pi$ 呈等比级数分布，低维高频像“秒针”区分相邻词，高维低频像“时针”感知长距位置；更重要的是，利用三角和差公式，$PE_{pos+k}$ 可以表示为 $PE_{pos}$ 的固定线性变换，让模型有潜力学习相对位置关系。对照源码：[examples/02_positional_encoding.py](../examples/02_positional_encoding.py) 与 [02_positional_encoding.md](../notes/02_positional_encoding.md) 。

---

## 四、训练工程细节与关键 Q&A

#### Q4：论文中的 Noam 学习率调度为什么先升后降？和现在的 Warmup + Cosine 有什么区别？

原论文第 5.3 节使用的学习率公式（常称 **Noam Scheduler**）如下：

$$
lrate = d_{\text{model}}^{-0.5} \cdot \min\left(\text{step\_num}^{-0.5},\ \text{step\_num} \cdot \text{warmup\_steps}^{-1.5}\right)
$$

- 当 `step_num < warmup_steps`（论文设为 `4000` ）时，右边一项更小，学习率随步数**线性热身上升**；超过 `4000` 步后，左边一项更小，学习率按 $\text{step}^{-0.5}$ **平滑衰减**。
- **为什么需要 Warmup？** 训练初期参数和 Adam 的二阶矩估计都还不稳定，直接用大学习率容易导致梯度爆炸或 Post-Norm 训练崩溃。
- **现代演进**：如今大模型预训练通常把后半段的幂律衰减替换为 **Cosine Decay** 或 **WSD（Warmup-Stable-Decay）**，在本仓库 [examples/11_train_transformer.py](../examples/11_train_transformer.py) 中，我们已经亲手用 `LinearLR + CosineAnnealingLR` 跑通了这一经典流程。

#### Q5：什么是 Label Smoothing（标签平滑）？为什么它损害 PPL 却能提升 BLEU？

传统独热编码（One-Hot）把正确答案概率设为 `1.0` 、其余设为 `0.0` ，模型会为了追求极端自信而把正确的 `logit` 推向正无穷，导致过拟合。论文设置 $\epsilon_{ls} = 0.1$ ，将目标概率分布改为“正确答案占 `0.9` ，其余 `0.1` 均匀分给其他词”。
- 这会让模型主动保持一点“不确定性”，因此交叉熵和 **PPL（困惑度）会略微变差**；
- 但它有效抑制了过度自信，显著增强了泛化能力，最终在真实解码时让 **准确率和 BLEU 分数双双提高**（我们在 [examples/11_train_transformer.py](../examples/11_train_transformer.py) 与 [examples/12_poetry_couplet.py](../examples/12_poetry_couplet.py) 中也使用了 `label_smoothing=0.1` ）。

#### Q6：什么是 PPL（困惑度）和 BLEU？

- **PPL（Perplexity）**：等于交叉熵损失的指数 $e^{\text{Loss}}$ ，直观理解就是“模型在预测下一个词时平均在多少个等概率候选词之间犹豫”。**PPL 越低**，说明模型对语言概率分布的拟合越准。
- **BLEU（Bilingual Evaluation Understudy）**：机器翻译的经典自动评测指标，统计生成译文与人类参考译文之间 1-gram 到 4-gram 词组的精确率重合度，并加入短句长度惩罚。**BLEU 越高**，翻译质量越接近人工参考。

#### Q7：推理时为什么用 Beam Search 并加上长度惩罚 $\alpha = 0.6$ ？

Greedy Search 每步只取概率最大的词，容易陷入局部最优；论文测试阶段采用 `beam_size = 4` 的束搜索，并用长度惩罚因子 $\alpha = 0.6$ 消除模型偏爱生成过短句子的倾向（因为连乘越多小于 `1` 的概率总乘积越小）。本仓库已在 [examples/10_decoding_strategies.py](../examples/10_decoding_strategies.py) 中手写实现了 Greedy、Beam Search 与 Top-p 核采样。

---

## 五、实验结果与消融实验解析（Table 2 & Table 3）

### 5.1 机器翻译主实验（Table 2）

<div align="center">
  <img src="./assets/01_attention_is_all_you_need/table2_bleu_flops.png" alt="Table 2: BLEU scores and Training Cost" width="85%" />
</div>

- 在 WMT 2014 英德（EN-DE）测试集上，`Transformer (big)` 取得 `28.4` BLEU，比当时所有公开模型（包括集成模型）高出 `2.0+` BLEU；英法（EN-FR）取得 `41.8` BLEU。
- **最震撼的是算力效率**：`Transformer (base)` 仅用 $3.3 \times 10^{18}$ FLOPs（8 块 P100 训 12 小时）就击败了以往所有集成模型；`Transformer (big)` 仅用前人不到 $1/4$ 的训练算力就刷新了单模型记录。

### 5.2 核心消融实验（Table 3）

<div align="center">
  <img src="./assets/01_attention_is_all_you_need/table3_ablation.png" alt="Table 3: Variations on the Transformer architecture" width="88%" />
</div>

Table 3 在英德验证集（`newstest2013`）上系统性地回答了“超参数为什么这样选”：

| 组别 | 变量调整 | 核心实验结论 |
| :---: | :--- | :--- |
| **(A)** | 保持 $h \cdot d_k = 512$ 不变，改变头数 `h` （1, 4, 16, 32） | 单头（$h=1$）比最佳配置低 `0.9` BLEU；头太多（$h=32$，$d_k=16$）也会掉点，说明 $h=8$ 或 `16` 是表达力与子空间粒度的最佳平衡 |
| **(B)** | 仅减小键维度 $d_k$ （16, 32） | $d_k$ 变小会显著损伤质量（BLEU 从 `25.8` 降至 `25.1`），说明简单的点积相似度需要足够维度才能精准衡量语义匹配 |
| **(C)** | 增大层数 `N` 、模型宽度 $d_{\text{model}}$ 、FFN 维度 $d_{\text{ff}}$ | **模型越大越强**，缩放规律（Scaling）初现端倪：`big` 版（$N=6, d_{\text{model}}=1024, d_{\text{ff}}=4096$）PPL 降至 `4.33`，BLEU 升至 `26.4` |
| **(D)** | 调整 Dropout 与 Label Smoothing | 去掉 Dropout（`0.0`）PPL 恶化到 `5.77` ，证明残差 Dropout 对防过拟合极其重要；$\epsilon_{ls} = 0.0$ 时 PPL 最低（`4.67`）但 BLEU 不如 `0.1` |
| **(E)** | 用可学习位置嵌入替换正余弦位置编码 | 两者在定长验证集上表现几乎完全一致（PPL 同为 `4.92`），作者因正余弦具备长文本外推潜力而选择保留正余弦 |

---

## 六、从 2017 到现代大模型（2026）的演进清单

经典 Transformer 奠定了骨架，但今天的 LLaMA、Qwen、DeepSeek 等现代大模型几乎把里面的每一个组件都做了一轮工程升级——而这正是本仓库后续论文精读与第二阶段 `LLM-Pretrain-And-Infra` 实战的主线：

| 模块维度 | 经典 Transformer (2017) | 现代主流 LLM (2024–2026) | 演进动机与后续精读预告 |
| :--- | :--- | :--- | :--- |
| **整体架构** | Encoder-Decoder（双向编码 + 自回归解码） | **Decoder-Only**（纯因果自回归） | 统一预训练与对话生成范式，Scaling 效率更高 |
| **位置编码** | 正余弦绝对位置编码（相加到输入） | **RoPE（旋转位置编码）** | 用复数旋转矩阵天然表达相对距离，支持长文本外推（见第 02 篇 *RoFormer*） |
| **注意力机制** | 标准 MHA（所有头各自拥有 K/V） | **GQA / MLA** + **FlashAttention** | 大幅压缩 KV Cache 显存并解决 HBM 访存瓶颈（见第 03、06 篇） |
| **归一化位置与方式** | Post-Norm + LayerNorm | **Pre-Norm + RMSNorm** | 无需 Warmup 也能稳住深层梯度，去掉均值计算更快（见第 04 篇） |
| **前馈网络 (FFN)** | 两层 Linear + ReLU（4 倍升维） | **SwiGLU**（三矩阵门控，$\frac{8}{3} d_{\text{model}}$） | 门控机制提升非线性表达力，对齐总参数量（见第 05 篇） |
| **解码与调度** | Beam Search + Noam LR | **Top-p / Top-k** + **Cosine / WSD** | 消除重复退化与确定性枯燥输出（见第 07 篇） |
