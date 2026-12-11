<div align="center">

# 🧠 Transformer 从零手写实验室

**不调 `nn.Transformer` 黑盒，用逐行 PyTorch 代码、真实训练闭环与原论文图解，把黑盒拆成玻璃盒**

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![uv](https://img.shields.io/badge/Package-uv-DE5FE9)
![Paper Notes](https://img.shields.io/badge/Paper%20Notes-5%2F7%20Done-2EA44F)

[核心学习路线](#-一核心学习路线) · [经典论文精读](#-二经典论文精读paper-notes) · [现代 LLM 演进](#-三从经典-transformer-到现代大模型演进) · [快速运行](#-四快速开始与目录结构) · [全景路线](#-五个人全景学习路线矩阵)

</div>

---

## 💡 为什么做这个仓库？

学习 Transformer 时，最容易掉进两个极端：要么停留在“背八股文、看架构图”，一写代码就维度报错；要么直接调 `nn.Transformer`，始终搞不清掩码怎么广播、KV Cache 省在哪里、Loss 为什么不降。

这个仓库记录了**从零手写一个完整 Transformer 并让它真正“学会干活”的全过程**——不依赖现成高级封装，每一步都可以用普通笔记本 CPU 直接跑通验证：

- **🧩 零黑盒纯手写**：从 `Embedding`、`Positional Encoding`、`Multi-Head Attention` 到完整 `Encoder-Decoder` 总装，全部基于基础张量运算逐行手写，附带详尽中文维度注释；
- **📈 真实训练闭环（非玩具伪代码）**：不仅单模块能跑，还跑通了**变长序列翻转**（2000 步 100% 精确倒序）与 **《唐诗三百首》真实语料对诗**（1519 对诗句 100 Epoch 收敛，现场对出名句与原创下联）；
- **📑 原论文高清图解 + 现代 LLM 演进**：16 篇体系化笔记 + 7 篇奠基论文精读（直接截取 arXiv 原论文架构图与实验曲线），打通到 **LLaMA / Qwen / DeepSeek（RoPE、GQA、FlashAttention、SwiGLU）** 的演进逻辑；
- **💻 极低硬件门槛**：`uv sync` 一键配置环境，无 GPU 也能在几分钟内复现全套实验。

> [!NOTE]
> **模块 Tag 说明**
> - `导论`：架构全景与学习前置 · `Encoder`：编码器核心组件 · `Decoder`：掩码、交叉注意力与解码器 · `实战`：训练工程闭环与真实语料对诗

---

## 🧭 一、核心学习路线

| 章节与主题 | Tag | 核心要点 | 笔记与源码 |
| :--- | :---: | :--- | :--- |
| **00. 为什么需要 Transformer** | `导论` | 序列建模三类任务、RNN 串行与遗忘瓶颈、三大模型范式演化 | [笔记](./notes/00_overview.md) |
| **01. Token Embedding** | `Encoder` | 词表查表、`sqrt(d_model)` 缩放对齐、反向传播梯度更新 | [笔记](./notes/01_embedding.md) · [代码](./examples/01_embedding.py) |
| **02. Positional Encoding** | `Encoder` | 正余弦钟表频率、`register_buffer`、RoPE / ALiBi 位置编码对比 | [笔记](./notes/02_positional_encoding.md) · [代码](./examples/02_positional_encoding.py) |
| **03. Self-Attention** | `Encoder` | `Q/K/V` 维度对齐、`sqrt(d_k)` 方差推导、FlashAttention 加速生态 | [笔记](./notes/03_self_attention.md) · [代码](./examples/03_self_attention.py) |
| **04. Multi-Head Attention** | `Encoder` | 一次大矩阵合并投影、`view + transpose + contiguous` 拆拼头铁律 | [笔记](./notes/04_multi_head_attention.md) · [代码](./examples/04_multi_head_attention.py) |
| **05. Padding Mask** | `Encoder` | `PAD` 批对齐来源、`[B, 1, 1, S]` 广播屏蔽 4 维注意力分数 | [笔记](./notes/05_padding_mask.md) · [代码](./examples/05_padding_mask.py) |
| **06. Add & Norm** | `Encoder` | Post-Norm vs Pre-Norm、BatchNorm vs LayerNorm、RMSNorm 演进 | [笔记](./notes/06_add_norm.md) · [代码](./examples/06_add_Norm.py) |
| **07. Feed-Forward Network** | `Encoder` | 逐位置升维 4 倍、ReLU → GELU → SwiGLU 三代激活函数对比 | [笔记](./notes/07_ffn.md) · [代码](./examples/07_FFN.py) |
| **08. Transformer Encoder** | `Encoder` | 单层 `EncoderLayer`、Dropout 四处部署、`nn.ModuleList` 6 层堆叠 | [笔记](./notes/08_encoder.md) · [源码](./src/transformer_course/encoder.py) |
| **09. Causal Mask 与 Decoder 机制** | `Decoder` | Teacher Forcing 右移与曝光偏差、KV Cache、因果+Padding 组合掩码 | [笔记](./notes/09_causal_mask.md) · [代码](./examples/08_combined_mask.py) |
| **10. Cross-Attention** | `Decoder` | `Q` 来自 Decoder / `K,V` 来自 Encoder、`S_tgt × S_src` 跨序列对齐 | [笔记](./notes/10_cross_attention.md) · [代码](./examples/09_crossattention.py) |
| **11. Transformer Decoder** | `Decoder` | 3 子层 `DecoderLayer`、共享 `enc_output`、整行全遮蔽 `NaN` 保护 | [笔记](./notes/11_decoder.md) · [源码](./src/transformer_course/decoder.py) |
| **12. Output Layer 与权重绑定** | `Decoder` | 词表投影、训练不加 Softmax 防溢出原理、双重/三重 Weight Tying | [笔记](./notes/12_output_layer.md) · [源码](./src/transformer_course/transformer.py) |
| **13. 解码策略与推理优化** | `实战` | Greedy / Beam Search 长度惩罚、Top-p 核采样、KV Cache 与 GQA | [笔记](./notes/13_decoding_and_inference.md) · [代码](./examples/10_decoding_strategies.py) |
| **14. Transformer 训练工程体系** | `实战` | `ignore_index`、Label Smoothing、AdamW、Warmup+Cosine 与序列翻转闭环 | [笔记](./notes/14_training_engineering.md) · [代码](./examples/11_train_transformer.py) |
| **15. 完整模型总装与参数精算** | `实战` | `encode/decode/forward` 总装、Xavier 初始化、全链路维度与参数实测 | [笔记](./notes/15_full_transformer.md) · [源码](./src/transformer_course/transformer.py) |
| **16. 《唐诗三百首》真实语料对诗** | `实战` | 2440 汉字词表、1519 对真实诗句 100 Epoch 收敛与 Top-p 现场对诗 | [代码](./examples/12_poetry_couplet.py) |

---

## 📑 二、经典论文精读（Paper Notes）

> 索引主页：[paper_notes/README.md](./paper_notes/README.md)（含原论文高清截图、数学推导、深度 Q&A 与本仓库源码逐行对照）

| 序号 | 论文标题 | 核心关注点 | 关联章节 | 状态 |
| :---: | :--- | :--- | :---: | :---: |
| 01 | [*Attention Is All You Need* (2017)](./paper_notes/01_attention_is_all_you_need.md) | Transformer 原始架构、Scaled Dot-Product、Weight Tying、Label Smoothing | 00～15 全篇 | ✅ 已完成 |
| 02 | [*RoFormer: Enhanced Transformer with Rotary Position Embedding* (2021)](./paper_notes/02_roformer_rope.md) | RoPE 旋转位置编码、对半切分实现与相对距离内积性质 | [02](./notes/02_positional_encoding.md) | ✅ 已完成 |
| 03 | [*FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness* (2022)](./paper_notes/03_flashattention.md) | GPU HBM / SRAM 分块在线 Softmax、IO 复杂度与显存优化 | [03](./notes/03_self_attention.md) | ✅ 已完成 |
| 04 | *On Layer Normalization in the Transformer Architecture* (2020) & *RMSNorm* (2019) | Pre-Norm vs Post-Norm 梯度理论分析与均方根归一化简化 | [06](./notes/06_add_norm.md) | 📝 计划中 |
| 05 | *GLU Variants Improve Transformer* (2020) | SwiGLU 门控线性单元与 `8/3 d_model` 参数对齐设计 | [07](./notes/07_ffn.md) | 📝 计划中 |
| 06 | [*GQA: Training Generalized Multi-Query Transformer Models* (2023)](./paper_notes/06_gqa.md) | MHA → GQA → MQA 显存吞吐权衡与 5% Uptraining 转换 | [13](./notes/13_decoding_and_inference.md) | ✅ 已完成 |
| 07 | [*The Curious Case of Neural Text Degeneration* (2019)](./paper_notes/07_nucleus_sampling.md) | Beam Search 退化原因分析与 Top-p 核采样动态截断 | [13](./notes/13_decoding_and_inference.md) | ✅ 已完成 |

---

## 🔄 三、从经典 Transformer 到现代大模型演进

| 核心维度 | 原始 Transformer (2017) | 现代主流 LLM 标配演进 | 对应精讲 |
| :--- | :--- | :--- | :---: |
| **整体拓扑** | Encoder-Decoder 双塔结构 | 纯 **Decoder-only** 自回归统一架构 | [00](./notes/00_overview.md) · [09](./notes/09_causal_mask.md) |
| **位置编码** | Sinusoidal 正弦余弦绝对位置编码 | **RoPE** 旋转相对位置编码（支持 PI / NTK / YaRN 外推） | [02](./notes/02_positional_encoding.md) · [论文 02](./paper_notes/02_roformer_rope.md) |
| **注意力算子** | 标准显式矩阵注意力（显存 $O(L^2)$） | **FlashAttention** IO 感知分块计算（显存 $O(L)$） | [03](./notes/03_self_attention.md) · [论文 03](./paper_notes/03_flashattention.md) |
| **多头机制** | 标准 MHA（KV 头数 = Q 头数） | **GQA / MLA** 分组或潜在压缩（大幅压缩 KV Cache） | [13](./notes/13_decoding_and_inference.md) · [论文 06](./paper_notes/06_gqa.md) |
| **归一化与残差** | Post-Norm + LayerNorm | **Pre-Norm + RMSNorm**（深层梯度直通、计算更省） | [06](./notes/06_add_norm.md) |
| **前馈网络 FFN** | 两层线性 + ReLU | **SwiGLU** 双通道门控 FFN（或稀疏 **MoE**） | [07](./notes/07_ffn.md) |
| **推理解码** | Beam Search | **Temperature + Top-p 核采样** + **KV Cache** | [13](./notes/13_decoding_and_inference.md) · [论文 07](./paper_notes/07_nucleus_sampling.md) |
| **训练工程** | Adam + Noam 调度 + FP32 | **AdamW + Warmup & Cosine / WSD + BF16 AMP** | [14](./notes/14_training_engineering.md) |

---

## 🚀 四、快速开始与目录结构

本项目使用 `uv` 管理 Python 环境（Python `>= 3.12`，CPU / Apple Silicon Mac / NVIDIA GPU 均可运行）：

```bash
# 1. 同步虚拟环境与依赖
uv sync

# 2. 运行任意单模块示例
.venv/bin/python examples/04_multi_head_attention.py
.venv/bin/python examples/09_crossattention.py

# 3. 运行完整架构、解码策略与训练闭环
.venv/bin/python src/transformer_course/transformer.py
.venv/bin/python examples/10_decoding_strategies.py
.venv/bin/python examples/11_train_transformer.py
.venv/bin/python examples/12_poetry_couplet.py
```

<details>
<summary>📁 展开查看完整项目目录结构</summary>

```text
Transformer/
├── src/transformer_course/          # 模块化核心结构（encoder.py / decoder.py / transformer.py）
├── examples/                        # 01 ~ 12 按学习顺序可独立运行的脚本与训练闭环
├── notes/                           # 00 ~ 15 与知识体系一一对应的深度学习笔记与 Q&A
│   └── assets/                      # 笔记配图与可视化图表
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
└── README.md                        # 仓库总导航
```

</details>

---

## 🗺️ 五、个人全景学习路线矩阵

> 个人主页与全系列仓库总览：[lizhuofan-curry](https://github.com/lizhuofan-curry)

| 阶段 | 仓库 | 核心学习内容 | 状态 |
| :---: | :--- | :--- | :---: |
| **阶段一** | **Transformer**（本仓库） | 经典架构手写实践、训练闭环与 7 篇奠基论文精读 | 🏁 即将收官 (`5/7` 论文) |
| **阶段二** | [LLM-Pretrain-And-Infra](https://github.com/lizhuofan-curry/LLM-Pretrain-And-Infra) | `hugging-infra` 架构与系统打卡（GQA/MLA、RoPE、**MoE**、SSM、反向/显存账本）+ BPE、`datatrove` 清洗去重、`MiniLLM` 组装与写诗预训练 | 🔜 12-13 开营 |
| **阶段三** | `LLM-PostTrain-And-vLLM` | SFT / LoRA / QLoRA / 拒绝采样 + PPO / GRPO-RLVR / DPO + 24GB 4090 约束下的 vLLM 投机解码、量化与压测上线 | 📅 2027-01 |
| **视觉支线** | `Diffusion-And-GAN` | Vanilla GAN / DCGAN / WGAN-GP → DDPM / DDIM / CFG → Latent Diffusion → DiT / Flow Matching | 📅 独立专题 |
| **综合实战** | `ShanYang-Doctor` & `QShop-VL` | 垂直领域大模型与多模态视觉大模型端到端项目 | 📅 2027-02 |
| **阶段四** | `AI-Agent-Engineering` | FastAPI + RAG（GraphRAG/Agentic RAG）+ LangGraph + MCP & Agent Skills | 📅 2027 春季 |
