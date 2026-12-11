# Paper Notes（经典论文精读）

> **返回导航**：[README.md](../README.md)

这里专门沉淀 Transformer 与现代大语言模型架构演进脉络上的经典论文精读笔记，与偏重底层手写推导的 [`notes/`](../notes/) 学习笔记相互呼应——**每一篇论文都直接解答了我们在手写代码时遇到的一个核心架构演进问题**。

---

## 计划精读清单与章节联动

| 序号 | 论文标题 | 核心解决的问题与关键词 | 对应 `notes/` 章节 | 状态 |
| :---: | :--- | :--- | :--- | :---: |
| 01 | [*Attention Is All You Need* (Vaswani et al., 2017)](./01_attention_is_all_you_need.md) | 彻底抛弃 RNN 循环结构：Scaled Dot-Product Attention、Multi-Head、Sinusoidal PE、Weight Tying、Label Smoothing 与 Noam 学习率调度 | [00 导论](../notes/00_overview.md) ～ [15 完整总装](../notes/15_full_transformer.md) | ✅ 已完成 |
| 02 | *RoFormer: Enhanced Transformer with Rotary Position Embedding* (Su et al., 2021) | 为什么绝对位置编码难以长文本外推？用复数旋转矩阵让 `Q·K` 内积天然只依赖相对词距 | [02 Positional Encoding](../notes/02_positional_encoding.md) | 📝 计划中 |
| 03 | *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (Dao et al., 2022) | 注意力真正的瓶颈在显存读写带宽（HBM vs SRAM）：分块 Tiling + Online Softmax 将 $O(L^2)$ 显存降至 $O(L)$ | [03 Self-Attention](../notes/03_self_attention.md) | 📝 计划中 |
| 04 | *On Layer Normalization in the Transformer Architecture* (Xiong et al., 2020) & *Root Mean Square Layer Normalization* (Zhang & Sennrich, 2019) | 为什么 Post-Norm 离开 Warmup 就训崩，而 Pre-Norm 能轻松堆到上百层？为什么去掉均值中心化的 RMSNorm 更快且不掉点？ | [06 Add & Norm](../notes/06_add_norm.md)、[14 训练工程](../notes/14_training_engineering.md) | 📝 计划中 |
| 05 | *GLU Variants Improve Transformer* (Shazeer, 2020) | 从单路 ReLU/GELU 到双路门控 SwiGLU：为什么把隐藏维从 `4d` 调整为 `8/3 d` 能在等参数量下显著提升效果？ | [07 Feed-Forward Network](../notes/07_ffn.md) | 📝 计划中 |
| 06 | *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* (Ainslie et al., 2023) | 长序列推理的 KV Cache 显存墙：如何在 MHA 的质量与 MQA 的极致吞吐之间找到黄金平衡点？ | [04 Multi-Head Attention](../notes/04_multi_head_attention.md)、[13 解码与推理优化](../notes/13_decoding_and_inference.md) | 📝 计划中 |
| 07 | *The Curious Case of Neural Text Degeneration* (Holtzman et al., 2019) | 为什么概率最大化搜索（Greedy / Beam Search）在开放生成中总会陷入无聊的复读机循环？Top-p（Nucleus 核采样）的诞生 | [13 解码与推理优化](../notes/13_decoding_and_inference.md) | 📝 计划中 |

---

## 单篇论文精读模板约定

后续每篇精读笔记统一按以下 5 个模块沉淀：
1. **一句话核心贡献（TL;DR）**：这篇论文改了 Transformer 的哪一块积木？带来了什么量化收益？
2. **时代痛点与动机**：在它之前大家怎么做的，卡在了什么数学或硬件瓶颈上？
3. **核心方法与公式推演**：与本仓库手写代码逐行对照，看清改动前后的张量与公式差异。
4. **关键实验结论与消融分析**：哪些设计真正贡献了涨点，哪些只是次要细节？
5. **现代工业界落地现状**：在今天的 LLaMA / Qwen / DeepSeek / vLLM 中是如何被实际采用的？
