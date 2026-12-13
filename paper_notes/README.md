# 经典论文精读（Paper Notes）

在从零手写 Transformer 全部核心组件与训练闭环的基础上，本目录沉淀 **Transformer 奠基论文及现代大模型核心演进论文** 的深度精读笔记。

> 每篇精读均包含：**原论文高清架构/实验图解 + 关键问题深度 Q&A + 数学推导 + 本仓库 PyTorch 源码逐行对照 + 现代大模型工业界演进**。

## 论文精读总览

| 序号 | 论文标题 | Tag | 核心解决的问题与关键词 | 关联源码与笔记 | 状态 |
| :---: | :--- | :---: | :--- | :--- | :---: |
| 01 | [*Attention Is All You Need* (Vaswani et al., 2017)](./01_attention_is_all_you_need.md) | 架构奠基 | 彻底抛弃 RNN/CNN，以 Scaled Dot-Product Attention、Multi-Head、PE 与残差归一化奠定现代大模型基石 | [transformer.py](../src/transformer_course/transformer.py)<br>[00~15 全篇](../README.md) | ✅ 已完成 |
| 02 | [*RoFormer: Enhanced Transformer with Rotary Position Embedding* (Su et al., 2021)](./02_roformer_rope.md) | 位置编码 | 为什么绝对位置编码难以长文本外推？用复数旋转矩阵让 `Q·K` 内积天然只依赖相对词距 | [02_positional_encoding.py](../examples/02_positional_encoding.py)<br>[02 Positional Encoding](../notes/02_positional_encoding.md) | ✅ 已完成 |
| 03 | [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (Dao et al., 2022)](./03_flashattention.md) | 访存优化 | 为什么传统 Attention 在长序列下受限于显存带宽（HBM）？分块计算与 Online Softmax 如何省显存并提速 | [03_self_attention.py](../examples/03_self_attention.py)<br>[03 Self-Attention](../notes/03_self_attention.md) | ✅ 已完成 |
| 04 | [*On Layer Normalization in the Transformer Architecture* (2020) & *RMSNorm* (2019)](./04_prenorm_rmsnorm.md) | 归一化 | 为什么现代 LLM 全用 Pre-RMSNorm 替代 Post-LayerNorm？梯度稳定性推导与去掉均值中心的提速收益 | [06_add_Norm.py](../examples/06_add_Norm.py)<br>[06 Add & Norm](../notes/06_add_norm.md) | ✅ 已完成 |
| 05 | [*GLU Variants Improve Transformer* (Shazeer, 2020)](./05_swiglu.md) | 前馈网络 | 为什么 LLaMA/Qwen 把 ReLU FFN 换成 SwiGLU？门控线性单元与 $\frac{8}{3} d_{\text{model}}$ 参数对齐原理 | [07_FFN.py](../examples/07_FFN.py)<br>[07 Feed-Forward Network](../notes/07_ffn.md) | ✅ 已完成 |
| 06 | [*GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints* (Ainslie et al., 2023)](./06_gqa.md) | 推理缓存 | 如何在不掉点的前提下把 KV Cache 显存砍掉 75%？MHA → GQA → MQA 架构权衡与 5% Uptraining 转换策略 | [10_decoding_strategies.py](../examples/10_decoding_strategies.py)<br>[13 解码与推理优化](../notes/13_decoding_and_inference.md) | ✅ 已完成 |
| 07 | [*The Curious Case of Neural Text Degeneration* (Holtzman et al., 2019)](./07_nucleus_sampling.md) | 解码策略 | 为什么 Greedy/Beam Search 在开放生成中会“车轱辘话”重复？Top-p 核采样如何兼顾连贯与多样性 | [10_decoding_strategies.py](../examples/10_decoding_strategies.py)<br>[13 解码与推理优化](../notes/13_decoding_and_inference.md) | ✅ 已完成 |

---

## 目录结构约定

```text
paper_notes/
├── README.md                              # 本索引页
├── assets/                                # 按论文编号分目录存放原论文高清截图与自制图解
│   ├── 01_attention_is_all_you_need/      # Fig 1, Fig 2, Table 1, Table 2, Table 3
│   └── ...
└── 01_attention_is_all_you_need.md        # 逐篇深度精读
```
