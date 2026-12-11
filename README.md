# Transformer 入门实践与底层原理

> **仓库定位**：本仓库专注于 **Transformer 底层原理、核心组件手写实践与相关经典论文精读**（后续的大模型预训练、后训练对齐等内容将在独立仓库中展开）。

秉承 **“先亲手造轮子，再胸有成竹用轮子”** 的学习理念，从零拆解并手写 Transformer 的每一个核心组件：不仅跑通代码，更把每一步的 **直觉类比、数学公式、张量维度流转、工程防踩坑 Q&A 以及现代主流 LLM（LLaMA / Qwen / DeepSeek）的演进脉络** 沉淀成一一对应的体系化笔记。

---

## 一、学习路线与章节导航

整套内容按 **“导论全景 → 编码器（Encoder）拆解与组装 → 解码器（Decoder）、推理解码、训练工程与完整模型总装”** 三大阶段层层递进：

| 序号 | 所属阶段 | 章节主题 | 配套代码 | 学习笔记 | 核心要点 | 状态 |
| :---: | :---: | :--- | :--- | :--- | :--- | :---: |
| 00 | 阶段一：导论 | 为什么需要 Transformer 与架构全景 | — | [00_overview.md](./notes/00_overview.md) | 序列建模三类任务、RNN 串行与遗忘瓶颈、三大模型范式演化、基础自查与环境指南 | ✅ 已完成 |
| 01 | 阶段二：Encoder | Token Embedding（词嵌入） | [01_embedding.py](./examples/01_embedding.py) | [01_embedding.md](./notes/01_embedding.md) | 查表大字典、`sqrt(d_model)` 缩放对齐、反向传播梯度更新机制 | ✅ 已完成 |
| 02 | 阶段二：Encoder | Positional Encoding（正弦余弦位置编码） | [02_positional_encoding.py](./examples/02_positional_encoding.py) | [02_positional_encoding.md](./notes/02_positional_encoding.md) | 钟表频率、插空填表、`register_buffer`、Sinusoidal / Learned / RoPE / ALiBi 对比 | ✅ 已完成 |
| 03 | 阶段二：Encoder | Self-Attention（缩放点积自注意力） | [03_self_attention.py](./examples/03_self_attention.py) | [03_self_attention.md](./notes/03_self_attention.md) | `Q/K/V` 维度对齐、`sqrt(d_k)` 方差推导、4 步手算、FlashAttention 加速生态 | ✅ 已完成 |
| 04 | 阶段二：Encoder | Multi-Head Attention（多头注意力） | [04_multi_head_attention.py](./examples/04_multi_head_attention.py) | [04_multi_head_attention.md](./notes/04_multi_head_attention.md) | 一次大矩阵合并投影、`view + transpose + contiguous` 拆拼头铁律 | ✅ 已完成 |
| 05 | 阶段二：Encoder | Padding Mask（填充掩码） | [05_padding_mask.py](./examples/05_padding_mask.py) | [05_padding_mask.md](./notes/05_padding_mask.md) | `PAD` 批对齐来源、`[B, 1, 1, S]` 零额外显存广播屏蔽 4 维注意力列 | ✅ 已完成 |
| 06 | 阶段二：Encoder | Add & Norm（残差连接与层归一化） | [06_add_Norm.py](./examples/06_add_Norm.py) | [06_add_norm.md](./notes/06_add_norm.md) | Post-Norm vs Pre-Norm、BatchNorm vs LayerNorm、现代 RMSNorm 演进 | ✅ 已完成 |
| 07 | 阶段二：Encoder | Feed-Forward Network（逐位置前馈网络） | [07_FFN.py](./examples/07_FFN.py) | [07_ffn.md](./notes/07_ffn.md) | 逐位置升维 4 倍、ReLU → GELU → SwiGLU 三代激活函数手算对比 | ✅ 已完成 |
| 08 | 阶段二：Encoder | Transformer Encoder（完整编码器组装） | [encoder.py](./src/transformer_course/encoder.py) | [08_encoder.md](./notes/08_encoder.md) | 单层 `EncoderLayer`、Dropout 四处部署与倒置缩放、`nn.ModuleList` 6 层堆叠 | ✅ 已完成 |
| 09 | 阶段三：Decoder | Causal Mask 与 Decoder 核心机制 | [08_combined_mask.py](./examples/08_combined_mask.py) | [09_causal_mask.md](./notes/09_causal_mask.md) | Teacher Forcing 右移与曝光偏差、Prefill/Decode 与 KV Cache、因果+Padding 组合掩码 | ✅ 已完成 |
| 10 | 阶段三：Decoder | Multi-Head Cross-Attention（多头交叉注意力） | [09_crossattention.py](./examples/09_crossattention.py) | [10_cross_attention.md](./notes/10_cross_attention.md) | `Q` 来自 Decoder / `K,V` 来自 Encoder、`S_tgt × S_src` 长方形对齐、三种注意力通吃复用 | ✅ 已完成 |
| 11 | 阶段三：Decoder | Transformer Decoder（完整解码器组装） | [decoder.py](./src/transformer_course/decoder.py) | [11_decoder.md](./notes/11_decoder.md) | 3 子层 `DecoderLayer`、6 层堆叠共享 `enc_output`、整行全遮蔽 `NaN` 工程保护 | ✅ 已完成 |
| 12 | 阶段三：输出与推理 | Linear + Softmax 输出层与权重绑定 | [transformer.py](./src/transformer_course/transformer.py) | [12_output_layer.md](./notes/12_output_layer.md) | 语义空间到词表空间投影、训练不加 Softmax 防溢出原理、双重/三重 Weight Tying | ✅ 已完成 |
| 13 | 阶段三：输出与推理 | 解码策略与推理优化 | [10_decoding_strategies.py](./examples/10_decoding_strategies.py) | [13_decoding_and_inference.md](./notes/13_decoding_and_inference.md) | Greedy / Beam Search 长度惩罚、Top-p 核采样与 Temperature、KV Cache 显存公式与 GQA | ✅ 已完成 |
| 14 | 阶段三：训练与总装 | Transformer 训练工程体系 | [11_train_transformer.py](./examples/11_train_transformer.py) | [14_training_engineering.md](./notes/14_training_engineering.md) | `ignore_index`、Label Smoothing、AdamW、Warmup+Cosine、梯度裁剪与序列翻转收敛闭环 | ✅ 已完成 |
| 15 | 阶段三：训练与总装 | 完整 Transformer 模型总装与参数精算 | [transformer.py](./src/transformer_course/transformer.py) | [15_full_transformer.md](./notes/15_full_transformer.md) | `encode/decode/forward` 总装、Xavier 初始化防坑、全链路维度追踪与参数实测 | ✅ 已完成 |
| 16 | 阶段三：真实语料实战 | 《唐诗三百首》上句对下句训练与对诗 | [12_poetry_couplet.py](./examples/12_poetry_couplet.py) | — | 汉字词表、真实语料切分、100 Epoch 收敛与 Greedy / Top-p 现场对诗 | ✅ 已完成 |

---

## 二、从原始 Transformer 到现代主流 LLM 演进速查

本仓库不仅讲清 2017 原版架构，也在各章笔记中打通了通往现代大语言模型（LLaMA 3 / Qwen2.5 / DeepSeek 等）的核心组件演进逻辑：

| 核心维度 | 原始 Transformer (2017) | 现代主流 LLM 标配演进 | 对应精讲笔记 |
| :--- | :--- | :--- | :---: |
| **整体拓扑** | Encoder-Decoder 双塔结构 | 纯 **Decoder-only** 自回归统一架构 | [00](./notes/00_overview.md)、[09](./notes/09_causal_mask.md) |
| **位置编码** | Sinusoidal 正弦余弦绝对位置编码 | **RoPE** 旋转相对位置编码（支持长上下文外推） | [02](./notes/02_positional_encoding.md) |
| **注意力算子** | 标准显式矩阵注意力（显存 $O(L^2)$） | **FlashAttention** IO 感知分块计算（显存 $O(L)$） | [03](./notes/03_self_attention.md) |
| **多头机制** | 标准 MHA（KV 头数 = Q 头数） | **GQA** 分组查询注意力（大幅压缩 KV Cache 显存） | [04](./notes/04_multi_head_attention.md)、[13](./notes/13_decoding_and_inference.md) |
| **归一化与残差** | Post-Norm + LayerNorm | **Pre-Norm + RMSNorm**（深层梯度直通、计算更省） | [06](./notes/06_add_norm.md) |
| **前馈网络 FFN** | 两层线性 + ReLU | **SwiGLU** 双通道门控 FFN（或稀疏 MoE） | [07](./notes/07_ffn.md) |
| **推理解码** | Beam Search（无缓存说明） | **Temperature + Top-p 核采样** + **KV Cache** | [13](./notes/13_decoding_and_inference.md) |
| **训练工程** | Adam + Noam 调度 + FP32 | **AdamW + Warmup & Cosine Decay + BF16/FP16 AMP** | [14](./notes/14_training_engineering.md) |

---

## 三、经典论文精读（Paper Notes）

> 索引主页：[paper_notes/README.md](./paper_notes/README.md)

| 序号 | 论文标题 | 核心关注点 | 关联笔记章节 | 状态 |
| :---: | :--- | :--- | :---: | :---: |
| 01 | [*Attention Is All You Need* (2017)](./paper_notes/01_attention_is_all_you_need.md) | Transformer 原始架构、Scaled Dot-Product、Weight Tying、Label Smoothing | 00～15 全篇 | ✅ 已完成 |
| 02 | [*RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021)](./paper_notes/02_roformer_rope.md) | RoPE 旋转位置编码、对半切分实现与相对距离内积性质 | [02](./notes/02_positional_encoding.md) | ✅ 已完成 |
| 03 | [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (2022)](./paper_notes/03_flashattention.md) | GPU HBM / SRAM 分块在线 Softmax 与显存优化 | [03](./notes/03_self_attention.md) | ✅ 已完成 |
| 04 | *On Layer Normalization in the Transformer Architecture* (2020) & *RMSNorm* (2019) | Pre-Norm vs Post-Norm 梯度理论分析与均方根归一化简化 | [06](./notes/06_add_norm.md) | 📝 计划中 |
| 05 | *GLU Variants Improve Transformer* (2020) | SwiGLU 门控线性单元与 `8/3 d_model` 参数对齐设计 | [07](./notes/07_ffn.md) | 📝 计划中 |
| 06 | [*GQA: Training Generalized Multi-Query Transformer Models* (2023)](./paper_notes/06_gqa.md) | MHA → GQA → MQA 显存吞吐权衡与 5% Uptraining 转换 | [13](./notes/13_decoding_and_inference.md) | ✅ 已完成 |
| 07 | [*The Curious Case of Neural Text Degeneration* (2019)](./paper_notes/07_nucleus_sampling.md) | Beam Search 退化原因分析与 Top-p 核采样动态截断 | [13](./notes/13_decoding_and_inference.md) | ✅ 已完成 |

---

## 四、项目目录结构

```text
Transformer入门实践和底层原理/
├── src/
│   └── transformer_course/          # 模块化核心结构实现
│       ├── __init__.py
│       ├── encoder.py               # EncoderLayer 与完整 TransformerEncoder
│       ├── decoder.py               # DecoderLayer 与完整 TransformerDecoder
│       └── transformer.py           # TransformerOutputLayer 与完整 Transformer 模型
├── examples/                        # 按学习顺序可独立运行的单组件最小示例
│   ├── 01_embedding.py
│   ├── 02_positional_encoding.py
│   ├── 03_self_attention.py
│   ├── 04_multi_head_attention.py
│   ├── 05_padding_mask.py
│   ├── 06_add_Norm.py
│   ├── 07_FFN.py
│   ├── 08_combined_mask.py
│   ├── 09_crossattention.py
│   ├── 10_decoding_strategies.py    # Greedy / Beam Search / Top-p 与 GQA 实现
│   ├── 11_train_transformer.py      # 第 8 章全套训练工程与序列翻转闭环实战
│   └── 12_poetry_couplet.py         # 《唐诗三百首》真实语料上句对下句训练与对诗
├── notes/                           # 与整个知识体系一一对应的深度学习笔记与 Q&A
│   ├── assets/                      # 笔记配图与可视化图表目录
│   ├── 00_overview.md               # 导论：为什么需要 Transformer 与架构全景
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
│   ├── 11_decoder.md
│   ├── 12_output_layer.md           # Linear + Softmax 输出层与权重绑定
│   ├── 13_decoding_and_inference.md # 解码策略、KV Cache 与 GQA 推理优化
│   ├── 14_training_engineering.md   # Transformer 训练工程体系（Loss/AdamW/Warmup/AMP）
│   └── 15_full_transformer.md       # 完整 Transformer 总装、全链路维度与参数精算
├── paper_notes/                     # 经典论文精读笔记
│   ├── README.md                    # 论文精读索引与结构约定
│   ├── assets/                      # 原论文高清架构图与实验表格截图
│   ├── 01_attention_is_all_you_need.md
│   ├── 02_roformer_rope.md
│   ├── 03_flashattention.md
│   ├── 06_gqa.md
│   └── 07_nucleus_sampling.md
├── pyproject.toml                   # 项目依赖配置（uv 管理）
├── uv.lock                          # 依赖版本锁定文件
└── README.md                        # 仓库总导航与学习路线表
```

---

## 五、环境准备与快速运行

本项目使用 `uv` 管理 Python 虚拟环境（Python `>= 3.12`，普通笔记本 CPU / Apple Silicon Mac / GPU 均可直接运行核心组件示例）：

```bash
# 1. 同步虚拟环境与依赖
uv sync

# 2. 运行任意单模块最小示例
.venv/bin/python examples/04_multi_head_attention.py
.venv/bin/python examples/09_crossattention.py

# 3. 运行完整 Encoder、Decoder、Transformer 与解码/训练闭环
.venv/bin/python src/transformer_course/encoder.py
.venv/bin/python src/transformer_course/decoder.py
.venv/bin/python src/transformer_course/transformer.py
.venv/bin/python examples/10_decoding_strategies.py
.venv/bin/python examples/11_train_transformer.py
.venv/bin/python examples/12_poetry_couplet.py
```

---

## 六、系列路线规划

> 个人主页与全系列仓库导航：[lizhuofan-curry](https://github.com/lizhuofan-curry)

1. **阶段一（本仓库，✅ 已收官）**：Transformer 底层原理、核心组件手写实践与经典论文精读
2. **阶段二（[LLM-Pretrain-And-Infra](https://github.com/lizhuofan-curry/LLM-Pretrain-And-Infra)，🔄 进行中）**：现代大模型架构（GQA / MLA / RoPE / MoE / SSM）、反向传播与显存机制、BPE 分词器与从零预训练实战
3. **阶段三（后续独立仓库，📝 规划中）**：LLM 后训练优化与推理部署（SFT / LoRA / DPO / GRPO / vLLM），以及垂直领域与多模态端到端项目（`ShanYang-Doctor`、`QShop-VL`）
4. **阶段四（后续独立仓库，📝 规划中）**：AI Agent 全栈开发（FastAPI + RAG + LangGraph + MCP & Agent Skills）
