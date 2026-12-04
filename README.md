# Transformer 入门实践与底层原理

<p align="left">
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch" />
  <img src="https://img.shields.io/badge/进度-7%20%2F%2010%20模块已完成-2EA44F?style=flat-square" alt="Progress" />
  <img src="https://img.shields.io/badge/笔记风格-直觉拆解%20%2B%20维度对齐-0969DA?style=flat-square" alt="Style" />
</p>

> [!NOTE]
> **仓库定位**：本仓库专注于 **Transformer 底层原理、核心组件手写实践与经典论文精读**（后续的大模型预训练、后训练等内容将在独立仓库中展开）。

从零开始手写并理解 Transformer 的每一个核心组件：不仅跑通代码，更把每一步的**直觉类比、张量维度流转、工程细节与真实疑惑**沉淀成与代码一一对应的学习笔记。

---

## 一、核心模块数据流与当前进度

```mermaid
flowchart LR
    A["01 Token Embedding ✅"] --> B["02 Positional Encoding ✅"]
    B --> C["03 Self-Attention ✅"]
    C --> D["04 Multi-Head Attention ✅"]
    M1["05 Padding Mask ✅"] -.-> D
    M2["08 Causal Mask 📝"] -.-> D
    D --> E["06 Add & Norm ✅"]
    E --> F["07 Feed-Forward (FFN) ✅"]
    F --> G["09 Encoder & Decoder 📝"]
    G --> H["10 完整 Transformer 📝"]
```

---

## 二、分阶段学习路线

### 阶段 1：输入表示层（让模型读懂“词义”与“顺序”）

| 序号 | 模块主题 | 配套代码 | 学习笔记 | 核心关键词与直觉 | 状态 |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 01 | Token Embedding（词嵌入） | [01_embedding.py](./examples/01_embedding.py) | [01_embedding.md](./notes/01_embedding.md) | 查表字典、`sqrt(d_model)` 缩放、反向传播更新机制 | ✅ |
| 02 | Positional Encoding（位置编码） | [02_positional_encoding.py](./examples/02_positional_encoding.py) | [02_positional_encoding.md](./notes/02_positional_encoding.md) | 256 组钟表频率、插空填表、`register_buffer`、广播相加 | ✅ |

### 阶段 2：核心计算与网络层（理解注意力、掩码与特征加工）

| 序号 | 模块主题 | 配套代码 | 学习笔记 | 核心关键词与直觉 | 状态 |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 03 | Self-Attention（缩放点积注意力） | [03_self_attention.py](./examples/03_self_attention.py) | [03_self_attention.md](./notes/03_self_attention.md) | 图书馆查书（`Q/K/V`）、维度对齐、Flash Attention 生态 | ✅ |
| 04 | Multi-Head Attention（多头注意力） | [04_multi_head_attention.py](./examples/04_multi_head_attention.py) | [04_multi_head_attention.md](./notes/04_multi_head_attention.md) | 8 个审稿人视角、`view + transpose + contiguous`、GQA 演进 | ✅ |
| 05 | Padding Mask（填充掩码） | [05_padding_mask.py](./examples/05_padding_mask.py) | [05_padding_mask.md](./notes/05_padding_mask.md) | 2 维对齐成 `[B, 1, 1, S]` 广播、Batch 补 `0` 来源 | ✅ |
| 06 | Add & Norm（残差连接与层归一化） | [06_add_Norm.py](./examples/06_add_Norm.py) | [06_add_norm.md](./notes/06_add_norm.md) | Pre-Norm vs Post-Norm、`sublayer` 传参、BatchNorm vs LayerNorm | ✅ |
| 07 | Feed-Forward Network（前馈网络） | [07_FFN.py](./examples/07_FFN.py) | [07_ffn.md](./notes/07_ffn.md) | 逐位置升维 4 倍、ReLU / GELU / SwiGLU 三代演进 | ✅ |

### 阶段 3：模型组装与自回归生成（串联完整 Transformer）

| 序号 | 模块主题 | 配套代码 | 学习笔记 | 核心关键词与直觉 | 状态 |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 08 | Causal Mask（因果掩码） | `08_causal_mask.py` | `08_causal_mask.md` | 上三角遮罩、防止偷看未来词、Decoder 自回归关键 | 📝 |
| 09 | Encoder & Decoder（编码器与解码器） | `09_encoder_decoder.py` | `09_encoder_decoder.md` | 堆叠 Block、Cross-Attention 交互 | 📝 |
| 10 | 完整 Transformer 与训练推理 | `10_transformer.py` | `10_transformer.md` | 权重共享、贪心/采样解码、完整训练闭环 | 📝 |

---

## 三、经典论文精读（Paper Notes）

> 入口索引：[paper_notes/README.md](./paper_notes/README.md)

| 序号 | 论文 | 关注重点 | 状态 |
| :---: | :--- | :--- | :---: |
| 01 | *Attention Is All You Need* (2017) | Transformer 原始架构、Scaled Dot-Product、Positional Encoding | 📝 计划中 |
| 02 | *RoFormer: Rotary Position Embedding* (2021) | RoPE 旋转位置编码与长文本外推 | 📝 计划中 |
| 03 | *FlashAttention* (2022) | HBM / SRAM IO 感知分块计算、显存优化 | 📝 计划中 |

---

## 四、快速开始

本项目使用 `uv` 管理 Python 虚拟环境（`.venv`）：

```bash
# 1. 同步虚拟环境与依赖
uv sync

# 2. 运行任意章节的独立示例（以第 07 章为例）
.venv/bin/python examples/07_FFN.py
```

<details>
<summary>点击展开完整项目目录结构</summary>

```text
Transformer入门实践和底层原理/
├── src/
│   └── transformer_course/    # 模块化组件与核心实现（逐步沉淀）
├── examples/                  # 按学习顺序可独立运行的最小示例
│   ├── 01_embedding.py
│   ├── 02_positional_encoding.py
│   ├── 03_self_attention.py
│   ├── 04_multi_head_attention.py
│   ├── 05_padding_mask.py
│   ├── 06_add_Norm.py
│   └── 07_FFN.py
├── notes/                     # 与示例一一对应的学习笔记与 Q&A
│   ├── assets/                # 笔记配图与可视化图表（热力图、架构图等）
│   ├── 01_embedding.md
│   ├── 02_positional_encoding.md
│   ├── 03_self_attention.md
│   ├── 04_multi_head_attention.md
│   ├── 05_padding_mask.md
│   ├── 06_add_norm.md
│   └── 07_ffn.md
├── paper_notes/               # 经典论文精读（Attention Is All You Need、RoPE 等）
│   └── README.md
├── pyproject.toml             # 项目依赖配置
├── uv.lock                    # 依赖锁定文件
└── README.md                  # 总导航与学习进度表
```

</details>

---

## 五、笔记编写约定

每篇笔记统一保持以下结构，确保后续随时翻看都能一眼回想起来：
1. **前言与核心动机**：先用生活化直觉讲清“为什么需要这个模块”。
2. **数学维度与代码对齐**：把代码每一步与张量形状变化、真实运行输出一一对应。
3. **高频疑问 Q&A**：沉淀学习过程中的真实卡点与底层原理思考。
4. **总结与延伸思考**：串联现代大模型演进方向（如 RoPE、GQA、RMSNorm、SwiGLU）。
