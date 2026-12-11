<div align="center">

[← 上一篇：Attention Is All You Need](./01_attention_is_all_you_need.md) | [论文精读索引](./README.md) | [下一篇：FlashAttention →](./03_flashattention.md)

</div>

# 02. *RoFormer*（RoPE 旋转位置编码精读与源码对照）

**RoFormer: Enhanced Transformer with Rotary Position Embedding**
Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, Yunfeng Liu | [arXiv 2104.09864](https://arxiv.org/pdf/2104.09864) | [苏剑林 · 科学空间原博](https://spaces.ac.cn/archives/8265) | Neurocomputing 2024 (Preprint 2021) | Zhuiyi Technology

> **延伸学习与参考资料**
>
> - **本仓库配套实现与笔记**：[02_positional_encoding.md](../notes/02_positional_encoding.md) · [examples/02_positional_encoding.py](../examples/02_positional_encoding.py)
> - **理论对照**：[新版《动手学深度学习》10.6 节：自注意力与位置编码](https://zh.d2l.ai/)
> - **官方实现与现代工业界基准**：[ZhuiyiTechnology/roformer](https://github.com/ZhuiyiTechnology/roformer) · LLaMA / Qwen / DeepSeek 等主流开源模型 `apply_rotary_pos_emb` 标准实现

---

## 目录

- [TL;DR（一句话精华）](#tldr一句话精华)
- [一、时代痛点：为什么“相加式”位置编码难以长文本外推？](#一时代痛点为什么相加式位置编码难以长文本外推)
- [二、核心直觉与二维手算：用“旋转”替代“相加”](#二核心直觉与二维手算用旋转替代相加)
- [三、工程高效实现与“对半切分”深度解析](#三工程高效实现与对半切分深度解析)
  - [3.1 为什么需要“秒针到时针”多组转速？](#31-为什么需要秒针到时针多组转速)
  - [3.2 相邻配对 vs LLaMA 对半切分（`rotate_half`）与内存连续性](#32-相邻配对-vs-llama-对半切分rotate_half与内存连续性)
  - [3.3 关键 Q&A：放置位置、为什么每层重转、Encoder/Decoder 区别](#33-关键-qa放置位置为什么每层重转encoderdecoder-区别)
- [四、远程衰减特性与原论文实验验证（Figure 2 & Figure 3）](#四远程衰减特性与原论文实验验证figure-2--figure-3)
- [五、现代大模型长上下文外推演进（PI / NTK / YaRN）](#五现代大模型长上下文外推演进pi--ntk--yarn)

---

## TL;DR（一句话精华）

经典 Transformer 把位置编码**相加**到词向量上，导致位置信息与词义混杂、长文本外推能力差；*RoFormer* 提出 **RoPE（Rotary Position Embedding，旋转位置编码）**，不改变向量模长，而是通过复数/二维旋转矩阵对每一层注意力中的 `Q` 和 `K` 按绝对位置 `m` 旋转 $m\theta$ 角度，从而让注意力内积 $Q \cdot K^T$ **天然只依赖于相对词距 `m - n`** ，同时兼具远程衰减特性与极低的工程开销，成为 LLaMA、Qwen、DeepSeek 等现代大模型的绝对标配。

---

## 一、时代痛点：为什么“相加式”位置编码难以长文本外推？

在经典 Transformer（见 [02_positional_encoding.md](../notes/02_positional_encoding.md) ）中，位置向量 $P_m$ 是**直接相加**到输入词向量 $X_m$ 上的：

$$
\tilde{X}_m = X_m + P_m
$$

当计算第 `m` 个词的 Query 与第 `n` 个词的 Key 的点积注意力打分时，展开会出现 4 项交叉：

$$
q_m^T k_n = (X_m + P_m)^T W_Q^T W_K (X_n + P_n) = X_m^T W_Q^T W_K X_n + X_m^T W_Q^T W_K P_n + P_m^T W_Q^T W_K X_n + P_m^T W_Q^T W_K P_n
$$

这带来了两个根本性问题：
1. **语义与位置耦合**：绝对位置向量和词义向量混在一起做线性投影，随着网络层数加深，底层注入的位置信号容易被层层揉搓稀释。
2. **长文本外推崩塌**：训练时若只见过 `512` 长度的句子，推理突然出现第 `1000` 个词，模型遇到从未见过的绝对位置模式，注意力分布会剧烈失真。

但语言学真正关心的是 **相对距离 `m - n`**（例如“猫”和“抓”隔了几个词），而不是它们恰好出现在整篇文章的第几个字。RoPE 的目标非常明确：找到一种编码方式 $f_q(x_m, m)$ 和 $f_k(x_n, n)$ ，使得它们的内积严格只依赖于词向量本身和 **相对距离 `m - n`**：

$$
\langle f_q(x_m, m),\ f_k(x_n, n) \rangle = g(x_m, x_n, m - n)
$$

---

## 二、核心直觉与二维手算：用“旋转”替代“相加”

<div align="center">
  <img src="./assets/02_roformer_rope/fig1_rope_implementation.png" alt="Figure 1: Implementation of Rotary Position Embedding (RoPE)" width="88%" />
</div>

### 2.1 二维平面手算：亲眼见证“绝对旋转 → 相对内积”

把二维向量想象成时钟表盘上的指针：不改变指针长度，第 `m` 个位置的向量就绕原点逆时针旋转 $m\theta$ 角度：

$$
\mathbf{R}_m = \begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix}
$$

取最简单的步长 $\theta = 90^\circ$ ，假设原始向量均为 $q = [1, 0]$ 、$k = [1, 0]$ ：
- **情况 A（ $m=1, n=2$ ，相距 1 步）**：
  - $q_1$ 转 $90^\circ$ 变成 $[0, 1]$ ；$k_2$ 转 $180^\circ$ 变成 $[-1, 0]$ 。
  - 点积 $q_1 \cdot k_2 = 0 \times (-1) + 1 \times 0 = 0$ 。
- **情况 B（ $m=0, n=1$ ，依然相距 1 步）**：
  - $q_0$ 转 $0^\circ$ 变成 $[1, 0]$ ；$k_1$ 转 $90^\circ$ 变成 $[0, 1]$ 。
  - 点积 $q_0 \cdot k_1 = 1 \times 0 + 0 \times 1 = 0$ 。

无论把句子整体挪到文章第几百页，只要两词相距 $(m - n)$ 步，旋转后的夹角永远只取决于 $(n - m)\theta$ 。因为旋转矩阵满足正交性 $\mathbf{R}_m^T \mathbf{R}_n = \mathbf{R}_{n - m}$ ：

$$
(\mathbf{R}_m q)^T (\mathbf{R}_n k) = q^T \mathbf{R}_m^T \mathbf{R}_n k = q^T \mathbf{R}_{n - m} k
$$

---

## 三、工程高效实现与“对半切分”深度解析

### 3.1 为什么需要“秒针到时针”多组转速？

真实单头维度通常为 $d_k = 64$ 或 `128` （偶数），RoPE 将其切分成 $d_k / 2$ 对二维坐标，并沿用经典正余弦的几何级数频率公式：

$$
\theta_i = 10000^{-2i / d_k}, \qquad i \in \{0, 1, \dots, d_k / 2 - 1\}
$$

- **如果全部转速都很快（秒针）**：隔几个词就转满 $360^\circ$ 回到原点，造成周期混叠（分不清隔了 1 个词还是 7 个词）；
- **如果全部转速都很慢（时针）**：相邻词之间夹角几乎为零，模型分不清“我爱你”和“你爱我”；
- **快慢结合**：低维像秒针精细分辨局部语序，高维像时针感知数千词外的长距上下文。

### 3.2 相邻配对 vs LLaMA 对半切分（`rotate_half`）与内存连续性

直接构造稀疏的 $d_k \times d_k$ 旋转大矩阵做乘法太浪费算力，原论文在 **Equation (34)** 给出了向量的逐元素分解实现：

<div align="center">
  <img src="./assets/02_roformer_rope/eq34_efficient_rotation.png" alt="Equation 34: Efficient realization of rotary matrix multiplication" width="85%" />
</div>

原论文采用的是**相邻配对** `[x0, y0, x1, y1]`，但写代码时必须每隔一位跳着切片（`0::2` 和 `1::2`，内存不连续），算完后还要再用 `torch.stack + flatten` 做一次交错重排（且 TensorRT 等推理引擎对复数算子 `view_as_complex` 支持不佳）。

因此，**LLaMA、Qwen 等现代大模型工程实现统一改用“上下两排对半切分”**：把 4 维向量 `[1, 2, 3, 4]` 对半劈开，前半截 `[1, 2]` 全当 `x` 排，后半截 `[3, 4]` 全当 `y` 排，上下对齐的每一列组成一对表盘：

```text
            第1对(快)   第2对(慢)
x 排（前半截）:   1          2
y 排（后半截）:   3          4
```

套用二维旋转 $(x\cos\theta - y\sin\theta,\ y\cos\theta + x\sin\theta)$ ：

```text
[ 新 x' 排 ]     [  x 排 ]              [ -y 排 ]
[ 新 y' 排 ]  =  [  y 排 ] * cos_m  +   [  x 排 ] * sin_m
                 └─就是原向量 q─┘      └─上下交换，上面取负号─┘
```

- **内存连续性优势**：`q[..., :half]` 和 `q[..., half:]` 各自是**一整块紧挨着的连续内存**，纯实数算子 `torch.cat((-x2, x1), dim=-1)` 一次整块拷贝即可，算完 `q * cos_m + rotate_half(q) * sin_m` 直接就是最终张量，省去了任何交错重排开销。而且由于投影矩阵 $W_Q, W_K$ 是可学习的，对半配对与相邻配对在数学上完全等价。

```python
import torch

def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """将最后一维对半切分，后半截取负放前面、前半截放后面"""
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((-x2, x1), dim=-1)

def apply_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    在单层 Attention 内部对 Q 和 K 施加 RoPE（V 不旋转）
    Args:
        q, k: [batch_size, num_heads, seq_len, head_dim]
        cos, sin: [1, 1, seq_len, head_dim]
    """
    q_rot = (q * cos) + (rotate_half(q) * sin)
    k_rot = (k * cos) + (rotate_half(k) * sin)
    return q_rot, k_rot
```

### 3.3 关键 Q&A：放置位置、为什么每层重转、Encoder/Decoder 区别

#### Q1：RoPE 在代码里的放置位置与经典 Transformer 有何本质区别？

```text
【经典 Transformer（本仓库 src/transformer_course/transformer.py）】
token_ids ─► Embedding ─► (+) Positional Encoding  <── 只在最底部“加一次”
                            │
                            ▼
                Layer 1 ~ Layer N（层内不再碰位置编码）

【现代大模型 RoPE（LLaMA / Qwen / DeepSeek）】
token_ids ─► Embedding ─► (最底部不加任何位置编码)
                            │
                            ▼
                ┌──────────────────────────────────────────┐
                │  Layer 1 ~ Layer N（每层 Attention 内部） │
                │  x ─► 投影出 Q, K, V 并分头              │
                │  Q, K = apply_rope(Q, K, cos, sin)       │
                │  V 保持原样，绝对不旋转！                 │
                │  scores = Q @ K^T / sqrt(d_k)            │
                └──────────────────────────────────────────┘
```

#### Q2：为什么每经过一层 Attention 都要重新旋转一次？

1. **上一层的输出早就“忘掉”旋转角度了**：第 1 层里虽然旋转了 `Q` 和 `K` 来算权重，但**`V` 并没有旋转**；加权求和 $\text{Softmax}(QK^T / \sqrt{d_k}) \cdot V$ 把多个词的 `V` 揉在了一起，紧接着又经过残差与 FFN 非线性变换，传给第 2 层的隐藏状态里不再保留纯粹的旋转角。
2. **RoPE 是“打分时的尺子”，而不是“纹身”**：每次计算 `Q @ K^T` 的那一瞬间现场给 `Q, K` 扭转角度，只为了精准度量相对距离；算完后加权纯净的 `V` 传向下一层。

#### Q3：Encoder 层和 Decoder 层都要这样做吗？

| 注意力类型 | 是否做 RoPE | 原因 |
| :--- | :---: | :--- |
| **Encoder 的 Self-Attention** | **需要** | 源句内部词与词存在明确的相对顺序 |
| **Decoder 的 Masked Self-Attention** | **需要** | 目标句内部词与词存在明确的相对顺序（现代 Decoder-Only 大模型全部如此） |
| **Decoder 的 Cross-Attention** | **通常不做** | `Q` 来自目标句、`K/V` 来自源句，跨语言语序可能倒装，强行套用 `m - n` 相对距离无物理意义 |

---

## 四、远程衰减特性与原论文实验验证（Figure 2 & Figure 3）

### 4.1 远程衰减（Long-Term Decay）

<div align="center">
  <img src="./assets/02_roformer_rope/fig2_long_term_decay.png" alt="Figure 2: Long-term decay of RoPE" width="82%" />
</div>

论文第 3.4.3 节通过 Abel 变换证明：在 $\theta_i = 10000^{-2i/d}$ 设定下，随着两个词元之间的 **相对距离 `m - n` 不断增大，注意力内积的理论上限呈整体衰减趋势**（局部带小幅振荡）。这非常符合自然语言的先验直觉——大多数情况下，距离越近的词语义关联越强，距离越远关联越弱。

### 4.2 预训练与下游任务表现

<div align="center">
  <img src="./assets/02_roformer_rope/fig3_pretraining_loss.png" alt="Figure 3: Evaluation of RoPE in language modeling pre-training" width="88%" />
</div>

- **预训练收敛明显加速**（Figure 3）：无论是替换 BERT 的绝对位置编码（左图），还是加入线性注意力 PerFormer 中（右图），使用 RoPE 都能在相同训练步数下获得更低的训练 Loss 与更快的收敛速度。
- **机器翻译与 GLUE 下游**：在 WMT 2014 英德翻译上，RoFormer 将基准 Transformer 的 BLEU 从 `27.3` 提升至 `27.5`；在 GLUE 6 项任务上整体显著优于原版 BERT（尤其在语义相似度与文本匹配任务如 MRPC `89.5 vs 88.9`、QQP `86.4 vs 71.2` 上提升明显）。

---

## 五、现代大模型长上下文外推演进（PI / NTK / YaRN）

虽然 RoPE 的相对内积性质让模型具备一定的长度外推基础，但如果训练窗口是 `4K` 、推理直接拉到 `32K` ，高维低频与低维高频依然会遇到未见过的大角度相位问题。现代大模型在 RoPE 之上演化出了三大经典长上下文扩展方案：

1. **Position Interpolation（位置内插，PI）**：把位置索引整体按比例压缩（如 $m \to m / 8$ ），强行塞回训练时见过的 `[0, 4K]` 范围，但会损失局部相邻词的分辨率，需要少量微调恢复。
2. **NTK-Aware 缩放**：核心洞见是“不能把秒针也等比放慢！”——直接把高频信息挤糊了会丢精度。因此改为调大基底 `base`（例如从 `10000` 调大到 `500000` 或 `1000000`），让 **高频秒针几乎不变**（保局部语序），主要放慢 **低频时针的转速**（扩长程视野）。
3. **YaRN（Yet another RoPE extensioN）**：按频率波段把维度分成三组精细处理（高频不插值、低频纯内插、中频平滑过渡），并配合注意力温度缩放因子，以极低微调成本支撑 `128K ~ 1M` 超长上下文。
