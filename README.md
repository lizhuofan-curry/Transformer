# Transformer 入门实践与底层原理

> **仓库定位**：本仓库专注于 **Transformer 底层原理、核心组件手写实践与相关经典论文精读**（后续的大模型预训练、后训练等内容将在独立仓库中展开）。

从零开始手写并理解 Transformer 的每一个核心组件：不仅跑通代码，更把每一步的**直觉原理、张量维度变化、代码细节和常见疑问**沉淀成一一对应的学习笔记。

---

## 学习路线与目录导航

| 序号 | 章节主题 | 配套示例（`examples/`） | 学习笔记（`notes/`） | 状态 |
| :---: | :--- | :--- | :--- | :---: |
| 01 | Token Embedding（词嵌入） | [01_embedding.py](./examples/01_embedding.py) | [01_embedding.md](./notes/01_embedding.md) | ✅ 已完成 |
| 02 | Positional Encoding（正弦余弦位置编码） | [02_positional_encoding.py](./examples/02_positional_encoding.py) | [02_positional_encoding.md](./notes/02_positional_encoding.md) | ✅ 已完成 |
| 03 | Self-Attention（缩放点积注意力） | [03_self_attention.py](./examples/03_self_attention.py) | [03_self_attention.md](./notes/03_self_attention.md) | ✅ 已完成 |
| 04 | Multi-Head Attention（多头注意力） | [04_multi_head_attention.py](./examples/04_multi_head_attention.py) | [04_multi_head_attention.md](./notes/04_multi_head_attention.md) | ✅ 已完成 |
| 05 | Padding Mask（填充掩码） | [05_padding_mask.py](./examples/05_padding_mask.py) | [05_padding_mask.md](./notes/05_padding_mask.md) | ✅ 已完成 |
| 06 | Add & Norm（残差连接与层归一化） | [06_add_Norm.py](./examples/06_add_Norm.py) | [06_add_norm.md](./notes/06_add_norm.md) | ✅ 已完成 |
| 07 | Feed-Forward Network（前馈网络） | [07_FFN.py](./examples/07_FFN.py) | [07_ffn.md](./notes/07_ffn.md) | ✅ 已完成 |
| 08 | Causal Mask（因果掩码） | `08_causal_mask.py` | `08_causal_mask.md` | 📝 计划中 |
| 09 | Encoder & Decoder（编码器与解码器） | `09_encoder_decoder.py` | `09_encoder_decoder.md` | 📝 计划中 |
| 10 | 完整 Transformer 模型与训练推理 | `10_transformer.py` | `10_transformer.md` | 📝 计划中 |

---

## 项目目录结构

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

---

## 快速运行

本项目使用 `uv` 管理 Python 虚拟环境（`.venv`）：

```bash
# 同步依赖环境
uv sync

# 按章节运行示例代码
.venv/bin/python examples/01_embedding.py
.venv/bin/python examples/02_positional_encoding.py
```

---

## 笔记编写约定

每篇笔记统一采用以下结构，确保后续复习一眼看懂：
1. **直觉与背景**：先用通俗例子讲清“为什么需要这个模块”。
2. **维度流转与代码拆解**：逐行对应代码与张量形状变化，结合真实运行输出核对。
3. **高频疑问 Q&A**：只记录核心概念与底层原理相关的思考和疑问。
