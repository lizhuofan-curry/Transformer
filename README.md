# Transformer 入门实践与底层原理

> **仓库定位**：本仓库专注于 **Transformer 底层原理、核心组件手写实践与相关经典论文精读**（后续的大模型预训练、后训练等内容将在独立仓库中展开）。

从零开始手写并理解 Transformer 的每一个核心组件：不仅跑通代码，更把每一步的**直觉原理、张量维度变化、代码细节和常见疑问**沉淀成一一对应的学习笔记。

---

## 一、学习路线与章节导航

| 序号 | 章节主题 | 配套代码 | 学习笔记 | 核心要点 | 状态 |
| :---: | :--- | :--- | :--- | :--- | :---: |
| 01 | Token Embedding（词嵌入） | [01_embedding.py](./examples/01_embedding.py) | [01_embedding.md](./notes/01_embedding.md) | 查表字典、`sqrt(d_model)` 缩放、反向传播更新机制 | ✅ 已完成 |
| 02 | Positional Encoding（正弦余弦位置编码） | [02_positional_encoding.py](./examples/02_positional_encoding.py) | [02_positional_encoding.md](./notes/02_positional_encoding.md) | 钟表频率、插空填表、`register_buffer`、RoPE 演进 | ✅ 已完成 |
| 03 | Self-Attention（缩放点积注意力） | [03_self_attention.py](./examples/03_self_attention.py) | [03_self_attention.md](./notes/03_self_attention.md) | `Q/K/V` 维度对齐、4 步手算、Flash Attention 加速生态 | ✅ 已完成 |
| 04 | Multi-Head Attention（多头注意力） | [04_multi_head_attention.py](./examples/04_multi_head_attention.py) | [04_multi_head_attention.md](./notes/04_multi_head_attention.md) | 合并投影、`view + transpose + contiguous`、GQA 演进 | ✅ 已完成 |
| 05 | Padding Mask（填充掩码） | [05_padding_mask.py](./examples/05_padding_mask.py) | [05_padding_mask.md](./notes/05_padding_mask.md) | `PAD` 产生来源、`[B, 1, 1, S]` 广播屏蔽 4 维分数 | ✅ 已完成 |
| 06 | Add & Norm（残差连接与层归一化） | [06_add_Norm.py](./examples/06_add_Norm.py) | [06_add_norm.md](./notes/06_add_norm.md) | Pre-Norm vs Post-Norm、`sublayer` 传参、BatchNorm vs LayerNorm | ✅ 已完成 |
| 07 | Feed-Forward Network（前馈网络） | [07_FFN.py](./examples/07_FFN.py) | [07_ffn.md](./notes/07_ffn.md) | 逐位置升维 4 倍、ReLU / GELU / SwiGLU 三代激活演进 | ✅ 已完成 |
| 08 | Transformer Encoder（完整编码器） | [encoder.py](./src/transformer_course/encoder.py) | [08_encoder.md](./notes/08_encoder.md) | 单层 `EncoderLayer`、`nn.ModuleList` 堆叠 6 层、端到端维度流转 | ✅ 已完成 |
| 09 | Causal Mask & Decoder 核心机制 | [08_combined_mask.py](./examples/08_combined_mask.py) | [09_causal_mask.md](./notes/09_causal_mask.md) | 因果/组合掩码、Teacher Forcing 右移、KV Cache、权重共享 | ✅ 已完成 |
| 10 | Multi-Head Cross-Attention（多头交叉注意力） | [09_crossattention.py](./examples/09_crossattention.py) | [10_cross_attention.md](./notes/10_cross_attention.md) | `Q` 来自 Decoder / `K,V` 来自 Encoder、`S_tgt × S_src` 权重对齐、只需原句 Padding Mask | ✅ 已完成 |
| 11 | Transformer Decoder（完整解码器） | [decoder.py](./src/transformer_course/decoder.py) | [11_decoder.md](./notes/11_decoder.md) | 3 子层 `DecoderLayer`、6 层堆叠、自动组合掩码与全遮蔽 `NaN` 保护 | ✅ 已完成 |
| 12 | 完整 Transformer 模型与训练推理 | `transformer.py` | `12_transformer.md` | 串联 Encoder + Decoder、权重共享（Weight Tying）、训练闭环与自回归生成 | 📝 计划中 |

---

## 二、经典论文精读（Paper Notes）

> 索引主页：[paper_notes/README.md](./paper_notes/README.md)

| 序号 | 论文标题 | 核心关注点 | 状态 |
| :---: | :--- | :--- | :---: |
| 01 | *Attention Is All You Need* (2017) | Transformer 原始架构、Scaled Dot-Product、Positional Encoding | 📝 计划中 |
| 02 | *RoFormer: Rotary Position Embedding* (2021) | RoPE 旋转位置编码与长文本外推 | 📝 计划中 |
| 03 | *FlashAttention* (2022) | HBM / SRAM IO 感知分块计算与显存优化 | 📝 计划中 |

---

## 三、项目目录结构

```text
Transformer入门实践和底层原理/
├── src/
│   └── transformer_course/    # 模块化组件与完整模型实现
│       ├── __init__.py
│       ├── encoder.py         # EncoderLayer 与完整 TransformerEncoder
│       └── decoder.py         # DecoderLayer 与完整 TransformerDecoder
├── examples/                  # 按学习顺序可独立运行的最小示例
│   ├── 01_embedding.py
│   ├── 02_positional_encoding.py
│   ├── 03_self_attention.py
│   ├── 04_multi_head_attention.py
│   ├── 05_padding_mask.py
│   ├── 06_add_Norm.py
│   ├── 07_FFN.py
│   ├── 08_combined_mask.py
│   └── 09_crossattention.py
├── notes/                     # 与代码一一对应的学习笔记与 Q&A
│   ├── assets/                # 笔记配图与可视化图表
│   ├── 01_embedding.md
│   ├── 02_positional_encoding.md
│   ├── 03_self_attention.md
│   ├── 04_multi_head_attention.md
│   ├── 05_padding_mask.md
│   ├── 06_add_norm.md
│   ├── 07_ffn.md
│   ├── 08_encoder.md
│   ├── 09_causal_mask.md
│   ├── 10_cross_attention.md
│   └── 11_decoder.md
├── paper_notes/               # 经典论文精读笔记
│   └── README.md
├── pyproject.toml             # 项目依赖配置
├── uv.lock                    # 依赖锁定文件
└── README.md                  # 总导航与学习进度表
```

---

## 四、快速运行

本项目使用 `uv` 管理 Python 虚拟环境（`.venv`）：

```bash
# 同步依赖环境
uv sync

# 运行单模块示例或完整编码器
.venv/bin/python examples/07_FFN.py
.venv/bin/python src/transformer_course/encoder.py
```

---

## 五、系列路线规划

1. **阶段一（本仓库）**：Transformer 底层原理与经典论文精读
2. **阶段二（后续独立仓库）**：LLM 预训练（Pre-training）
3. **阶段三（后续独立仓库）**：LLM 后训练与对齐（SFT / DPO / RL）
