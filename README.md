# Transformer 入门实践与底层原理

> **这是一份从零手写 Transformer 核心组件的学习指南与代码仓库。**
>
> 仓库专注于 **Transformer 底层原理、PyTorch 最小可运行示例与经典论文精读**，力求做到“代码跑得通、维度算得清、直觉讲得透”。（后续的大模型预训练与后训练部分将在独立仓库中展开。）

---

## 目录

为了方便按需学习与复习，各章节配套提供 **可独立运行的示例代码**（`examples/`）与 **详细学习笔记**（`notes/`），并标注了以下状态与标签：
* **`基础`**：Transformer 不可或缺的核心底座，建议按顺序精读并亲手运行代码。
* **`进阶`**：现代大模型（LLaMA、Qwen 等）的演进与底层工程优化方向。
* `✅` 已完成 ｜ `📝` 计划中

### 一、输入表示层

* **01. Token Embedding（词嵌入）** `基础` ✅
  * 笔记：[01_embedding.md](./notes/01_embedding.md) ｜ 代码：[01_embedding.py](./examples/01_embedding.py)
  * *内容导读*：理解词表查表字典、`sqrt(d_model)` 缩放的意义，以及 PyTorch 训练闭环中 Embedding 权重如何通过反向传播更新。
* **02. Positional Encoding（正弦余弦位置编码）** `基础` ✅
  * 笔记：[02_positional_encoding.md](./notes/02_positional_encoding.md) ｜ 代码：[02_positional_encoding.py](./examples/02_positional_encoding.py)
  * *内容导读*：用“钟表转速”与“九九乘法表+插空填表”拆解 `sin/cos` 编码、广播机制与 `register_buffer`；延伸对比现代大模型 **RoPE**。

### 二、注意力与掩码机制

* **03. Self-Attention（缩放点积自注意力）** `基础` ✅
  * 笔记：[03_self_attention.md](./notes/03_self_attention.md) ｜ 代码：[03_self_attention.py](./examples/03_self_attention.py)
  * *内容导读*：用“图书馆查书（`Q / K / V`）”彻底分清维度对齐逻辑，手算 4 步过程；延伸对比 PyTorch 原生 SDPA 与 **Flash Attention** 加速生态。
* **04. Multi-Head Attention（多头注意力机制）** `基础` ✅
  * 笔记：[04_multi_head_attention.md](./notes/04_multi_head_attention.md) ｜ 代码：[04_multi_head_attention.py](./examples/04_multi_head_attention.py)
  * *内容导读*：合并投影的工程技巧、`view + transpose + contiguous` 拆头拼头细节；延伸理解 **GQA（分组查询注意力）**。
* **05. Padding Mask（填充掩码）** `基础` ✅
  * 笔记：[05_padding_mask.md](./notes/05_padding_mask.md) ｜ 代码：[05_padding_mask.py](./examples/05_padding_mask.py)
  * *内容导读*：厘清 `PAD` 在 DataLoader 中的产生来源，以及 `[B, 1, 1, S]` 如何通过广播机制屏蔽 4 维注意力分数。
* **09. Causal Mask（因果掩码）** `基础` 📝
  * *计划内容*：上三角掩码实现、防止 Decoder 偷看未来信息。

### 三、网络层与模型组装

* **06. Add & Norm（残差连接与层归一化）** `基础` ✅
  * 笔记：[06_add_norm.md](./notes/06_add_norm.md) ｜ 代码：[06_add_Norm.py](./examples/06_add_Norm.py)
  * *内容导读*：梳理 `nn.Module` 与 `super().__init__()` 底层作用、Post-Norm vs Pre-Norm（及 `sublayer` 传参陷阱）、BatchNorm vs LayerNorm 对比与 **RMSNorm** 演进。
* **07. Feed-Forward Network（逐位置前馈网络）** `基础` ✅
  * 笔记：[07_ffn.md](./notes/07_ffn.md) ｜ 代码：[07_FFN.py](./examples/07_FFN.py)
  * *内容导读*：理解“先升维 4 倍再降维”与逐位置并行计算；用具体数字直观对比 **ReLU → GELU → SwiGLU** 三代激活函数。
* **08. Transformer Encoder（完整编码器）** `基础` ✅
  * 笔记：[08_encoder.md](./notes/08_encoder.md) ｜ 代码：[encoder.py](./src/transformer_course/encoder.py)
  * *内容导读*：完整串联单层 `EncoderLayer` 与端到端 `TransformerEncoder`；详解 `nn.ModuleList` 堆叠 6 层与 `nn.Sequential` 差异、`input_ids (B, L)` 到上下文表示 `(B, L, d_model)` 的端到端维度流转、4 维 Padding Mask 广播对齐以及 Tokenizer/DataLoader 数据来源。
* **10. Decoder & 完整 Transformer 模型** `进阶` 📝
  * *计划内容*：Decoder Layer、Cross-Attention 交互、权重共享（Weight Tying）与完整训练推理闭环。

---

## Paper Notes（经典论文精读）

> 索引主页：[paper_notes/README.md](./paper_notes/README.md)

* **01. *Attention Is All You Need* (2017)** 📝 —— Transformer 原始架构、Scaled Dot-Product、Positional Encoding
* **02. *RoFormer: Rotary Position Embedding* (2021)** 📝 —— RoPE 旋转位置编码与长文本外推
* **03. *FlashAttention* (2022)** 📝 —— HBM / SRAM IO 感知分块计算与显存优化

---

## 仓库结构

* `examples/`：按学习顺序组织的独立可运行脚本（每个模块都自带测试打印，跑完即可验证张量维度）。
* `notes/`：与示例代码一一对应的学习笔记，包含直觉类比、维度表格、高频疑问 Q&A 及 `assets/` 配图目录。
* `paper_notes/`：Transformer 及核心演进论文的精读笔记。
* `src/transformer_course/`：后续用于沉淀可复用的模块化组件代码。

---

## 快速开始

本项目使用 `uv` 管理 Python 虚拟环境（`.venv`）：

```bash
# 1. 同步虚拟环境与依赖
uv sync

# 2. 运行任意章节示例（以第 07 章为例）
.venv/bin/python examples/07_FFN.py
```

---

## 后续学习路线规划

本系列将拆分为三个职责清晰的独立仓库，逐步打通大模型全流程：
1. **阶段一（本仓库）**：Transformer 底层原理与经典论文精读
2. **阶段二（后续独立仓库）**：LLM 预训练（Pre-training）
3. **阶段三（后续独立仓库）**：LLM 后训练与对齐（SFT / DPO / RL）
