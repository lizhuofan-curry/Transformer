<div align="center">

[← 上一篇：FlashAttention](./03_flashattention.md) | [论文精读索引](./README.md) | [下一篇：SwiGLU →](./05_swiglu.md)

</div>

# 04. *Pre-Norm & RMSNorm*（深层梯度稳定性与均方根归一化精读）

1. **On Layer Normalization in the Transformer Architecture**
   Ruibin Xiong, Yunchang Yang, Di He, Kai Zheng, Shuxin Zheng, Chen Xing, Huishuai Zhang, Yanyan Lan, Liwei Wang, Tie-Yan Liu | [arXiv 2002.04745](https://arxiv.org/pdf/2002.04745) | ICML 2020 | Microsoft Research
2. **Root Mean Square Layer Normalization**
   Biao Zhang, Rico Sennrich | [arXiv 1910.07467](https://arxiv.org/pdf/1910.07467) | NeurIPS 2019 | University of Edinburgh

> **延伸学习与参考资料**
>
> - **本仓库配套实现与笔记**：[examples/06_add_Norm.py](../examples/06_add_Norm.py) · [06_add_norm.md](../notes/06_add_norm.md) · [14_training_engineering.md](../notes/14_training_engineering.md)
> - **关联前序论文**：[01. Attention Is All You Need](./01_attention_is_all_you_need.md)

---

## 目录

- [TL;DR（一句话精华）](#tldr一句话精华)
- [一、Post-Norm vs Pre-Norm：残差主干道的梯度动力学](#一post-norm-vs-pre-norm残差主干道的梯度动力学)
  - [1.1 结构拓扑差异（Figure 1）](#11-结构拓扑差异figure-1)
  - [1.2 均值场理论与各层梯度分布（Figure 3）](#12-均值场理论与各层梯度分布figure-3)
- [二、LayerNorm vs RMSNorm：重缩放不变性与计算精简](#二layernorm-vs-rmsnorm重缩放不变性与计算精简)
  - [2.1 公式推导与 2 维数值对比](#21-公式推导与-2-维数值对比)
  - [2.2 性能与收敛实测（Figure 2 & Table 2）](#22-性能与收敛实测figure-2--table-2)
- [三、PyTorch 源码实现与现代大模型演进](#三pytorch-源码实现与现代大模型演进)

---

## TL;DR（一句话精华）

经典 Transformer 采用 **Post-Norm**，归一化层卡在残差主干道上，导致初始化阶段顶层梯度剧烈放大而底层梯度萎缩，必须依赖 Warmup 才能避免训练崩溃；*Xiong et al. (2020)* 证明将归一化移入残差分支内部（**Pre-Norm**）可打通恒等映射的梯度直通路径，无需 Warmup 即可稳定收敛。同时，*Zhang & Sennrich (2019)* 指出 LayerNorm 的核心收益源于**重缩放不变性**（Re-scaling Invariance）而非均值平移，提出去掉均值中心与偏置项的 **RMSNorm**，在保持同等精度的前提下提升计算速度 `7% ~ 64%` —— 二者共同构成了 LLaMA、Qwen、DeepSeek 等现代大模型的归一化标配。

---

## 一、Post-Norm vs Pre-Norm：残差主干道的梯度动力学

### 1.1 结构拓扑差异（Figure 1）

<div align="center">
  <img src="./assets/04_prenorm_rmsnorm/fig1_post_vs_pre_ln.png" alt="Figure 1: Post-LN vs Pre-LN Transformer layer" width="46%" />
</div>

如原论文 **Figure 1** 所示，两者的核心区别仅在于 `LayerNorm` 位于残差相加的外侧还是内侧：

- **Post-LN（2017 经典写法）**：`x_{l+1} = Norm(x_l + Sublayer(x_l))`
- **Pre-LN（现代大模型主流写法）**：`x_{l+1} = x_l + Sublayer(Norm(x_l))`

*(注：采用 Pre-LN 时，在最后一层 Transformer Block 结束、送入输出投影头之前，通常会额外补加一层最终的 `Norm` 以稳定输出分布。)*

### 1.2 均值场理论与各层梯度分布（Figure 3）

<div align="center">
  <img src="./assets/04_prenorm_rmsnorm/fig3_gradient_norm.png" alt="Figure 3: Gradient norms across layers for Post-LN vs Pre-LN" width="90%" />
</div>

论文利用均值场理论（Mean Field Theory）严格分析了初始化时刻各层的梯度期望范数（**Figure 3**）：
- **Post-LN 的结构性失衡（橙色柱状图）**：由于主干道每次经过 `LayerNorm` 都会对信号方差进行重缩放，反向传播时梯度每经过一层便会乘以一个衰减因子。这导致**靠近输出端的顶层梯度极大，而靠近输入端的底层梯度迅速衰减**。若不配合精心调节的学习率 Warmup 阶段，直接使用较大学习率极易引发训练发散。
- **Pre-LN 的梯度直通（蓝色柱状图与折线）**：由于残差连接构成了一条未经 `Norm` 阻隔的恒等映射主干道，梯度期望在所有层之间保持高度均匀（不随层数 $L$ 增加而剧烈放大或消失），从而支持**直接取消 Warmup 并使用更激进的学习率调度**。

> **Pre-Norm 的潜在代价与现代补偿**：Pre-Norm 因为恒等主干道过于通畅，深层网络有时会出现“特征范数随层数膨胀、深层子模块贡献度下降（Representation Collapse）”的问题。为此，现代大模型进一步演化出了 **DeepNorm**、**QK-Norm**（对注意力内的 `Q` 和 `K` 额外做归一化，防 logits 溢出）以及 **Hybrid-Norm** 等增强策略。

---

## 二、LayerNorm vs RMSNorm：重缩放不变性与计算精简

### 2.1 公式推导与 2 维数值对比

在经典 LayerNorm 中，给定输入向量 $x \in \mathbb{R}^d$ ，需执行两步统计量计算（平移去中心 + 方差缩放）：

$$
\mu = \frac{1}{d}\sum_{i=1}^{d} x_i, \qquad \sigma = \sqrt{\frac{1}{d}\sum_{i=1}^{d} (x_i - \mu)^2 + \epsilon}, \qquad \bar{x}_i = \frac{x_i - \mu}{\sigma} \cdot \gamma_i + \beta_i
$$

*Zhang & Sennrich (2019)* 通过消融实验证明，LayerNorm 真正赋予网络训练稳定性的核心机制是**重缩放不变性（对输入整体尺度缩放不敏感）**，而**重中心不变性（减均值平移）几乎不起作用**。基于此，**RMSNorm** 直接省去了均值 $\mu$ 与偏置 $\beta$ ，仅保留均方根（Root Mean Square）缩放：

$$
\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2 + \epsilon}, \qquad \bar{x}_i = \frac{x_i}{\text{RMS}(x)} \cdot \gamma_i
$$

以二维向量 `x = [3, 4]`（`γ = 1`、忽略 $\epsilon$ ）为例：
- **LayerNorm**：需执行两遍全向量归约——先算均值 `3.5` 得 `[-0.5, 0.5]`，再算标准差 `0.5`，最终输出 `[-1, 1]`；
- **RMSNorm**：只需一遍平方和归约——算 $\text{RMS}(x) = \sqrt{(9 + 16)/2} \approx 3.536$ ，直接缩放得到 `[0.85, 1.13]`。

### 2.2 性能与收敛实测（Figure 2 & Table 2）

<div align="center">
  <img src="./assets/04_prenorm_rmsnorm/fig2_table2_rmsnorm.png" alt="Figure 2 and Table 2: RMSNorm BLEU convergence and speedup" width="88%" />
</div>

如原论文 **Figure 2 & Table 2** 所示：
- **精度与收敛速度**：RMSNorm 的验证集收敛曲线与 LayerNorm 高度重合（Test17 甚至略高 `23.7 vs 23.6`），证明去除均值中心化并未损害模型表达能力；
- **硬件执行效率**：在 GPU 上减少了一遍全向量求均值归约同步与 $\beta$ 偏置加法，训练耗时相比 LayerNorm 显著下降（在各类框架与模型上实现 **`7% ~ 64%` 的加速**）。

---

## 三、PyTorch 源码实现与现代大模型演进

在 PyTorch 2.x 中，官方已内置 `torch.nn.RMSNorm`；手写实现则只需短短数行（注意工程上需先将输入转为 `float32` 计算平方和防 `bf16 / fp16` 溢出，算完再转回原精度）：

```python
import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    """均方根层归一化（LLaMA / Qwen / DeepSeek 标配）"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. 转为 float32 累加平方，防止低精度训练下平方和溢出
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        # 2. 归一化后还原回输入精度并乘以可学习缩放参数 weight
        return (x_fp32 * rms).type_as(x) * self.weight
```

对照本仓库 [examples/06_add_Norm.py](../examples/06_add_Norm.py) 中的经典 `Post-Norm + LayerNorm`：只要将残差包裹顺序改为 `x = x + sublayer(self.norm(x))` 并把 `LayerNorm` 替换为上述 `RMSNorm`，即完成了从 2017 经典 Transformer 到现代大模型归一化范式的核心升级。
