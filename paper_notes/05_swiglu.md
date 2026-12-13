<div align="center">

[← 上一篇：Pre-Norm & RMSNorm](./04_prenorm_rmsnorm.md) | [论文精读索引](./README.md) | [下一篇：GQA →](./06_gqa.md)

</div>

# 05. *SwiGLU*（门控线性单元变体与前馈网络演进精读）

**GLU Variants Improve Transformer**
Noam Shazeer | [arXiv 2002.05202](https://arxiv.org/pdf/2002.05202) | 2020 | Google

> **延伸学习与参考资料**
>
> - **本仓库配套实现与笔记**：[examples/07_FFN.py](../examples/07_FFN.py) · [07_ffn.md](../notes/07_ffn.md)
> - **关联前序论文**：[01. Attention Is All You Need](./01_attention_is_all_you_need.md) · [04. Pre-Norm & RMSNorm](./04_prenorm_rmsnorm.md)

---

## 目录

- [TL;DR（一句话精华）](#tldr一句话精华)
- [一、时代痛点：从 ReLU 到 GELU 的单通道瓶颈](#一时代痛点从-relu-到-gelu-的单通道瓶颈)
- [二、核心方法：SwiGLU 双分支门控机制（Equation 6）](#二核心方法swiglu-双分支门控机制equation-6)
  - [2.1 为什么门控能与上下文语境动态交互？](#21-为什么门控能与上下文语境动态交互)
  - [2.2 为什么隐藏层维度设为 8/3 d_model？](#22-为什么隐藏层维度设为-83-d_model)
- [三、实验结果解析（Table 1 & Table 2）](#三实验结果解析table-1--table-2)
- [四、PyTorch 源码实现与现代大模型落地](#四pytorch-源码实现与现代大模型落地)

---

## TL;DR（一句话精华）

经典 Transformer 的前馈网络（FFN）采用 `ReLU` 或 `GELU` 单通道非线性映射，缺乏动态特征筛选机制；*Shazeer (2020)* 将 **GLU（门控线性单元）** 家族引入 Transformer FFN，系统对比了 ReGLU、GEGLU 与 **SwiGLU** 等变体。在**严格对齐总参数量与计算量**（将隐藏层维度缩减为 $\frac{8}{3} d_{\text{model}}$ ）的前提下，SwiGLU 与 GEGLU 在预训练困惑度与下游 GLUE 基准上均稳定优于传统 ReLU / GELU FFN，成为 LLaMA、Qwen、DeepSeek 等现代大模型的 FFN 标配。

---

## 一、时代痛点：从 ReLU 到 GELU 的单通道瓶颈

在经典 Transformer（见 [07_ffn.md](../notes/07_ffn.md) ）中，前馈网络由两层线性变换与逐元素激活函数组成：

$$
\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2
$$

1. **ReLU 的局限**：负半轴输入被直接截断为 `0` ，容易诱发神经元失活（Dying ReLU），且在零点处不可导。
2. **GELU 的改进**：BERT 与 GPT-2 采用平滑的高斯误差线性单元（GELU），保留微弱负区间梯度，改善了优化平稳性。
3. **共同瓶颈**：无论是 ReLU 还是 GELU，本质上仍属于**单通道映射**——每个隐藏神经元仅依赖自身的线性投影值独立激活，缺少分支间的乘法交互与动态门控筛选能力。

---

## 二、核心方法：SwiGLU 双分支门控机制（Equation 6）

<div align="center">
  <img src="./assets/05_swiglu/eq6_glu_variants.png" alt="Equation 6: GLU variants in Transformer FFN" width="82%" />
</div>

如论文 **Equation (6)** 所示，GLU 系列将传统单路升维拆分为**两条并行线性分支**并执行逐元素相乘（Hadamard Product `⊙`），再经过输出矩阵降维投影（现代大模型通常省略偏置项 `bias`）：

$$
\text{FFN}_{\text{SwiGLU}}(x, W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}) = \left(\text{Swish}_1(x W_{\text{gate}}) \odot x W_{\text{up}}\right) W_{\text{down}}
$$

其中 $\text{Swish}_1(x) = x \cdot \sigma(x)$ ，在 PyTorch 中对应内置算子 `F.silu(x)` 。

### 2.1 为什么门控能与上下文语境动态交互？

FFN 虽然逐词元（Position-wise）独立计算，但其输入 `x` 刚刚经过了前一步的 **Self-Attention（+ 残差连接）**，已经融入了整句话的上下文语义信号：
- **`gate` 分支（$x W_{\text{gate}}$）**：从 `x` 中读取当前上下文语境信号，经 `F.silu` 映射为平滑的门控放行系数；
- **`up` 分支（$x W_{\text{up}}$）**：提取对应的候选知识特征；
- **逐元素相乘形成二阶交互**：根据当前语境动态放大或抑制特定特征，且 `up` 分支不存在硬截断归零，梯度流通性更优。

### 2.2 为什么隐藏层维度设为 `8/3 d_model`？

设模型隐藏维度为 `d` （即 `d_model` ）：
- **经典 ReLU FFN（2 个权重矩阵）**：`W_1` 形状 `[d, 4d]`、`W_2` 形状 `[4d, d]`，总参数量为 $8d^2$ 。
- **SwiGLU FFN（3 个权重矩阵：$W_{\text{gate}}, W_{\text{up}}, W_{\text{down}}$ ）**：若仍保留 `4d` 隐藏维度，总参数量会升至 $12d^2$ （增加 `50%`）。为保持总参数量与矩阵乘加计算量与原版严格一致（同为 $8d^2$ ），令三矩阵隐藏维度 $d_{\text{ff}}$ 满足：

$$
3 \cdot d \cdot d_{\text{ff}} = 8d^2 \implies d_{\text{ff}} = \frac{8}{3} d_{\text{model}}
$$

*(注：在 LLaMA 等工程实现中，通常还会将 $\frac{8}{3} d_{\text{model}}$ 向上取整至 `128` 或 `256` 的倍数，以对齐 GPU Tensor Core 的硬件分块计算效率。)*

---

## 三、实验结果解析（Table 1 & Table 2）

<div align="center">
  <img src="./assets/05_swiglu/table1_perplexity.png" alt="Table 1: Heldout-set log-perplexity on T5" width="76%" />
</div>

<div align="center">
  <img src="./assets/05_swiglu/table2_glue.png" alt="Table 2: GLUE Language-Understanding Benchmark" width="90%" />
</div>

论文在参数量与计算量完全对齐的 T5 基准上进行了消融实验：
- **预训练困惑度（Table 1）**：无论在 `65,536` 步还是 `524,288` 步，`FFN_GEGLU`（`1.633`）与 `FFN_SwiGLU`（`1.636`）的验证集对数困惑度显著低于传统 `FFN_ReLU`（`1.677`）与 `FFN_GELU`（`1.679`）。
- **下游任务微调（Table 2）**：在 GLUE 基准上，GLU 门控变体（ReGLU `84.67`、SwiGLU `84.36`）在平均分上全面超越传统单通道 FFN（ReLU `83.80`、GELU `83.86`）。

---

## 四、PyTorch 源码实现与现代大模型落地

以下为现代大模型标准的无偏置 `SwiGLU` PyTorch 实现（对照本仓库 [examples/07_FFN.py](../examples/07_FFN.py) 中的经典双矩阵 FFN）：

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SwiGLU(nn.Module):
    """现代大模型标准 SwiGLU 前馈网络（LLaMA / Qwen / DeepSeek 标配）"""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # F.silu(x) 即 Swish_1(x) = x * sigmoid(x)
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
```

在工程权衡上，SwiGLU 以略微增加中间分支激活值显存占用为代价，换取了稳定的困惑度下降与更强的表达能力，是目前稠密模型与 MoE 专家内部 FFN 层的事实标准。
