# Transformer｜从原理到手写实现

用 PyTorch 从零学习 Transformer，记录每个模块的原理、张量形状、代码实现和实际运行结果。

这个仓库从头整理，先沿着 **输入表示 → Encoder → Decoder → 完整模型 → 训练与评估** 推进。每次完成一个能解释、能运行的小模块，再把它们连接起来。

## 当前进度

- [x] 在本地创建独立的 uv 项目环境，使用 Python 3.12。
- [x] 为 VS Code 选择项目内的 `.venv` 解释器。
- [x] 安装课程环境清单中的 20 个直接依赖，并补充 NumPy。
- [x] 验证全部 21 个直接依赖能正常导入。
- [x] 验证 PyTorch CPU 计算和 Mac GPU（MPS）基础计算。
- [ ] 开始提交 Token Embedding、位置编码和注意力等模块的实现。

以上环境验证来自本地实际运行结果。当前远程仓库以 README 为起点，代码、环境配置和实验记录将随学习逐步提交；尚未完成完整 Transformer 模型、训练实验或效果评测。

## 学习路线

| 顺序 | 内容 | 需要理解和验证的重点 |
| --- | --- | --- |
| 01 | Token Embedding | Token ID 如何变成向量；批次、序列与特征维度 |
| 02 | Positional Encoding | 为什么需要位置信息；正弦余弦编码如何计算并加入输入 |
| 03 | Scaled Dot-Product Attention | Q/K/V、缩放、Softmax 与加权求和 |
| 04 | Multi-Head Attention | 拆分多头、并行计算、拼接与输出投影 |
| 05 | Padding Mask 与 Causal Mask | 屏蔽补齐位置与未来位置；检查掩码是否真正生效 |
| 06 | Add & Norm 与 FFN | 残差连接、LayerNorm 和逐位置前馈网络 |
| 07 | Encoder | 组合各组件，检查单层与多层的数据流 |
| 08 | Decoder | 带掩码的自注意力、交叉注意力与解码端输入 |
| 09 | 完整 Transformer | 连接 Encoder、Decoder 和输出层 |
| 10 | 训练、生成与评估 | 损失、优化器、训练循环、解码策略与实际结果 |

后续专题：FlashAttention、稀疏注意力和滑动窗口注意力，在当前 Transformer 文档学习完成后再展开。

## 每个模块怎么学

1. **先解释问题**：这个模块解决什么问题，输入和输出是什么？
2. **写清张量形状**：标出 `B`（批大小）、`L`（序列长度）及各特征维度。
3. **亲手实现代码**：分小步完成，保留关键中间结果。
4. **运行一个小例子**：检查形状、数值和预期行为，而不只检查代码是否报错。
5. **记录真实结果**：保存运行方式、输出、遇到的问题和自己的解释。

阅读或借助 AI 理解代码，与独立完成实现分别记录；学习计划、已有代码和验证结果分别说明。

## 本地环境

| 项目 | 当前情况 |
| --- | --- |
| 操作系统 | macOS / Apple Silicon |
| Python | 3.12.15 |
| 环境与依赖管理 | uv，项目独立 `.venv` |
| 编辑器 | VS Code |
| 计算设备 | CPU；MPS 基础计算已通过 |
| PyTorch | 2.15.0 |
| torchvision / torchaudio | 0.29.2 / 2.11.1，已通过导入检查 |

版本来自当前本地安装与验证记录，不作为所有平台通用的版本组合保证。具体示例仍需逐个运行验证；后续提交 `pyproject.toml` 和 `uv.lock` 后，再以仓库中的配置恢复环境。

### 已配置的直接依赖

| 类别 | 包 |
| --- | --- |
| 深度学习与数值计算 | `torch`、`torchvision`、`torchaudio`、`numpy` |
| 模型、数据与微调 | `transformers`、`datasets`、`peft`、`accelerate` |
| 检索与分词 | `faiss-cpu`、`sentencepiece`、`tokenizers` |
| 绘图与 Notebook | `matplotlib`、`seaborn`、`jupyter`、`notebook` |
| 评估 | `evaluate`、`sacrebleu`、`rouge-score` |
| 视觉与多模态 | `timm`、`open-clip-torch`、`pillow` |

这份表记录已安装的完整课程环境清单，不表示当前每个模型模块都调用了所有包。导入检查通过，也不等于全部训练流程已经验证。

## 后续整理方式

随着代码实现推进，逐步整理为以下目录；目前尚未创建这些目录：

```text
src/          可复用的 Transformer 组件
examples/     小规模运行与验证示例
notes/        原理理解、形状推导与问题记录
experiments/  实验配置、运行方式与结果摘要
```

环境配置随代码提交，虚拟环境 `.venv`、本地缓存、密钥及大型模型权重不作为普通代码提交。

## 公开参考资料

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [The Annotated Transformer](https://nlp.seas.harvard.edu/annotated-transformer/)
- [PyTorch 文档](https://docs.pytorch.org/docs/stable/index.html)
- [PyTorch MPS 后端说明](https://docs.pytorch.org/docs/stable/notes/mps.html)

---

目标是逐步把“读过原理”变成“能解释、能实现、能验证”。
