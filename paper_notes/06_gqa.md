<div align="center">

[← 上一篇：RoFormer (RoPE)](./02_roformer_rope.md) | [论文精读索引](./README.md) | [下一篇：Nucleus Sampling →](./07_nucleus_sampling.md)

</div>

# 06. *GQA*（分组查询注意力精读与源码对照）

**GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints**
Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, Sumit Sanghai | [arXiv 2305.13245](https://arxiv.org/pdf/2305.13245) | EMNLP 2023 | Google Research

> **延伸学习与参考资料**
>
> - **本仓库配套实现与笔记**：[examples/10_decoding_strategies.py](../examples/10_decoding_strategies.py)（含 `GroupedQueryAttention` 手写实现与 KV 压缩验证）· [13_decoding_and_inference.md](../notes/13_decoding_and_inference.md)
> - **关联前期论文**：[01. Attention Is All You Need](./01_attention_is_all_you_need.md) · [02. RoFormer (RoPE)](./02_roformer_rope.md)

---

## 目录

- [TL;DR（一句话精华）](#tldr一句话精华)
- [一、时代痛点：自回归推理的“内存墙”（HBM vs SRAM）](#一时代痛点自回归推理的内存墙hbm-vs-sram)
- [二、核心方法：MHA → GQA → MQA 的架构权衡](#二核心方法mha--gqa--mqa-的架构权衡)
- [三、Uptraining：只用 5% 算力无痛改造已训好的 MHA 模型](#三uptraining只用-5-算力无痛改造已训好的-mha-模型)
- [四、本仓库 PyTorch 源码对照（存储 vs 计算分离）](#四本仓库-pytorch-源码对照存储-vs-计算分离)
- [五、实验结果与关键 Q&A（Table 1、Figure 3 & Figure 5）](#五实验结果与关键-qa-table-1figure-3--figure-5)
- [六、从 GQA 到 DeepSeek MLA（现代推理演进）](#六从-gqa-到-deepseek-mla现代推理演进)

---

## TL;DR（一句话精华）

在自回归解码阶段，标准 **MHA（多头注意力）** 需要从显存中反复搬运海量 KV Cache，导致推理速度严重卡在显存带宽上；而 **MQA（多查询注意力）** 让所有头共享同一份 KV，虽然极快但质量明显掉点。本文提出 **GQA（Grouped-Query Attention，分组查询注意力）** 作为两者的黄金折中——把 Query 头分成 `G` 组，每组共享一份 K/V，并证明只需对现有 MHA 模型的 KV 投影矩阵做 **Mean Pooling（均值池化）** 并以 **5%** 预训练步数微调（Uptraining），就能以接近 MQA 的推理速度获得几乎打平 MHA 的模型质量。

---

## 一、时代痛点：自回归推理的“内存墙”（HBM vs SRAM）

自回归解码时，模型每生成 1 个新 token，只需要计算当前 **1 个新词的 `Q`**，却必须回头与所有历史词的 `K, V`（即 **KV Cache**）做点积。这暴露了 GPU 硬件架构的天然瓶颈（Memory-Bandwidth Bound）：

| 存储层级 | 厨房类比 | 典型容量 | 传输速度 | 大模型推理中的角色 |
| :--- | :--- | :---: | :---: | :--- |
| **硬盘 (SSD)** | 地下冷库 | `1 TB+` | `~5 GB/s` | 存放模型权重文件与数据集 |
| **内存 (CPU RAM)** | 厨房大冰箱 | `16~128 GB` | `~50 GB/s` | 数据预处理与中转（注：Apple Silicon Mac 将 CPU/GPU 合并为 Unified Memory，而 NVIDIA 显卡为物理分离） |
| **显存 (GPU HBM / GDDR)** | 备菜大货架 | `24~80 GB` | `~2000 GB/s` | **存放模型权重、激活值与海量 KV Cache** |
| **片上缓存 (SRAM)** | 厨师手边小砧板 | **极小（几十 MB）** | **极快（`~20000 GB/s`）** | 焊死在计算核心旁，所有矩阵乘法必须在 SRAM 内完成 |

**核心矛盾**：GPU 计算核心算得极快，但每次算 1 个新 token，都必须把堆在 **HBM** 里的几十套历史 KV Cache 反复搬进 **SRAM**，算力核心大量时间都在“等搬菜”。**减少 KV Cache 的头数，就是直接减少 HBM 到 SRAM 的数据搬运量**。

---

## 二、核心方法：MHA → GQA → MQA 的架构权衡

<div align="center">
  <img src="./assets/06_gqa/fig2_mha_gqa_mqa.png" alt="Figure 2: Overview of MHA, GQA, and MQA" width="88%" />
</div>

如论文 Figure 2 所示，设模型总共有 `H` 个 Query 头（例如 `H = 32` 或图中的 `H = 8`）：

| 架构类型 | Query 头数 | K / V 头数 | 压缩机制与直觉 | KV Cache 显存比例（以 `H=32, G=8` 为例） |
| :--- | :---: | :---: | :--- | :---: |
| **MHA (Multi-Head)** | `H` | `H` | 1 对 1 专属服务，表达力最强 | `100%` |
| **GQA-`G` (Grouped-Query)** | `H` | `G` | 将 `H` 个 Q 分成 `G` 组，每组 `H/G` 个 Q 共享 1 套 K/V | **`8/32 = 25%`（砍掉 75%）** |
| **MQA (Multi-Query)** | `H` | `1` | 所有 `H` 个 Q 全部挤在 1 套 K/V 上，等价于 `GQA-1` | `1/32 = 3.125%` |

---

## 三、Uptraining：只用 5% 算力无痛改造已训好的 MHA 模型

在 2023 年，开源社区已经有大量耗费巨资训好的 MHA 模型（如 T5、LLaMA-1）。为了把它们低成本改造成 GQA，论文提出了两步走的 **Uptraining（增量适配训练）** 方案：

<div align="center">
  <img src="./assets/06_gqa/fig1_uptraining_mean_pool.png" alt="Figure 1: Mean pooling conversion from MHA to MQA/GQA" width="60%" />
</div>

1. **权重合并（Mean Pooling）**：将同一组内原本独立的 `H/G` 个投影矩阵 $W_K^{(i)}$ （以及 $W_V^{(i)}$ ）直接**求算术平均值**，合并成一个共享矩阵 $W_K^{\text{new}}$ ：
   - 论文在 Figure 4 中对比了 **Mean（求平均）**、**First（只留第一个头）** 和 **Random（随机重新初始化）** 三种策略，结果 **Mean Pooling 保留了最完整的多头特征，精度损失最小**。
   - **合并后是否还分散回旧权重？** 不再分散！旧的 `H` 套参数直接丢弃，模型结构永久改为只有 `G` 套 KV 权重；后续反向传播时，同组内多个 Q 头传回来的梯度会汇总到一起，共同更新这 1 套共享权重。
2. **轻量微调（`5%` 步数继续预训练）**：
   - 刚做完均值池化时，Embedding、FFN 知识库、LayerNorm 和所有 Q 矩阵都还保留着原模型 `95%+` 的知识，只是 Q 与新合并的 KV 之间配合略微生疏。
   - 因此无需从头重训，只需拿原预训练数据的 **5%** 继续顺着训练几步，模型就能迅速恢复精度。

---

## 四、本仓库 PyTorch 源码对照（存储 vs 计算分离）

在本仓库 [examples/10_decoding_strategies.py](../examples/10_decoding_strategies.py) 中，我们已经亲手实现了 `GroupedQueryAttention` 并验证了 `32` 个 Q 头配 `8` 个 KV 头时 `8/32 = 25%` 的压缩比例。工程上需要严格区分“**长期存储**”与“**瞬时计算**”：

1. **长期存储（KV Cache / HBM 中）**：只缓存压缩后的 **`[B, num_kv_heads, seq_len, d_k]`**（真实省下 75% 显存与搬运开销）。
2. **瞬时计算（搬入计算单元后）**：在算 `Q @ K^T` 之前，通过 `repeat_interleave(num_groups, dim=1)`（或在 FlashAttention 算子内直接按组号 `q_idx // group_size` 索引同一块内存，连物理复制都省去）将 KV 视图对齐到 `num_q_heads` 并行计算：

```python
# K, V 在 KV Cache 中仅存 [B, num_kv_heads, seq_len, d_k]
K_expanded = K.repeat_interleave(self.num_groups, dim=1)  # -> [B, num_q_heads, seq_len, d_k]
V_expanded = V.repeat_interleave(self.num_groups, dim=1)  # -> [B, num_q_heads, seq_len, d_k]
```

---

## 五、实验结果与关键 Q&A（Table 1、Figure 3 & Figure 5）

<div align="center">
  <img src="./assets/06_gqa/table1_results.png" alt="Table 1: Inference time and performance comparison" width="88%" />
</div>

<div align="center">
  <img src="./assets/06_gqa/fig3_speed_quality.png" alt="Figure 3: Tradeoff between inference time and quality" width="48%" />
  <img src="./assets/06_gqa/fig5_uptraining_steps.png" alt="Figure 5: Performance vs Uptraining proportion" width="48%" />
</div>

- **主实验结论（Table 1 & Figure 3）**：在 T5-XXL（仅用 `5%` 算力 Uptraining）上，原版 `MHA-XXL` 平均分 `47.2`、单样本耗时 `1.51 s`；`MQA-XXL` 耗时骤降至 `0.24 s`，但平均分掉到 `46.6`；而 **`GQA-8-XXL` 耗时仅 `0.28 s`（提速超 5 倍），平均分达到 `47.1`，几乎与 `MHA-XXL` 完全持平！**
- **Q：GQA 理论上限会超过 MHA 吗？把 Uptraining 比例从 `5%` 加到 `10%` 会反超吗？**
  - **不能（理论上限 `≤ MHA`）**。因为 GQA 把原本 `H` 套独立的 K/V 压缩成了 `G` 套，KV 的参数量和自由度实质上减少了。
  - 如论文 **Figure 5** 所示：当微调比例 $\alpha$ 从 `0` 增加到 `0.05`（`5%`）时，GQA 性能迅速恢复并逼近 MHA 红线；继续加大到 `0.10`（`10%`）时，曲线已经趋于平缓（边际收益递减），最终只是**贴近或打平 MHA**。GQA 真正的核心价值是在几乎不掉点的前提下，省下 75% 的 KV Cache 显存，从而在同等硬件预算下支持更大的 Batch Size 与更长的上下文窗口。

---

## 六、从 GQA 到 DeepSeek MLA（现代推理演进）

GQA 目前已成为 **LLaMA-2-70B、LLaMA-3、Qwen2/2.5、Mistral、Gemma** 等几乎所有主流开源大模型的标准注意力配置。而在此基础上，**DeepSeek-V2 / V3** 进一步提出了 **MLA（Multi-Head Latent Attention，多头潜在注意力）**：
- **GQA** 是“把 KV 头分组共享”（每组仍要存完整的 `K` 和 `V` 向量）；
- **MLA** 则是“把 KV 联合低秩压缩成一个极小的潜向量 `c_KV` 存进 KV Cache，推理时通过矩阵吸收技巧还原计算”，把 KV Cache 显存压到比 GQA 更低的水平——这也正是我们下一阶段 `LLM-Pretrain-And-Infra` 仓库第一项打卡的核心内容。
