<div align="center">

[← 上一篇：RoFormer (RoPE)](./02_roformer_rope.md) | [论文精读索引](./README.md) | [下一篇：GQA →](./06_gqa.md)

</div>

# 03. *FlashAttention*（IO 感知精确注意力精读与维度拆解）

**FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness**
Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré | [arXiv 2205.14135](https://arxiv.org/pdf/2205.14135) | [官方 GitHub (Dao-AILab)](https://github.com/Dao-AILab/flash-attention) | NeurIPS 2022 | Stanford & Hazy Research

> **延伸学习与参考资料**
>
> - **本仓库配套实现与笔记**：[examples/03_self_attention.py](../examples/03_self_attention.py) · [03_self_attention.md](../notes/03_self_attention.md) · [04_multi_head_attention.md](../notes/04_multi_head_attention.md)
> - **关联前序论文**：[01. Attention Is All You Need](./01_attention_is_all_you_need.md) · [06. GQA](./06_gqa.md)

---

## 目录

- [TL;DR（一句话精华）](#tldr一句话精华)
- [一、时代痛点：为什么标准 Attention 既慢又爆显存？](#一时代痛点为什么标准-attention-既慢又爆显存)
- [二、核心方法：Tiling（分块）+ Online Softmax + Recomputation](#二核心方法tiling分块-online-softmax--recomputation)
  - [2.1 全链路张量维度拆解（从拆散多头到合并多头）](#21-全链路张量维度拆解从拆散多头到合并多头)
  - [2.2 4 个数字推导 Online Softmax：为什么不用存草稿 `P` 也能零误差？](#22-4-个数字推导-online-softmax为什么不用存草稿-p-也能零误差)
  - [2.3 反向传播“用重算换显存”](#23-反向传播用重算换显存)
- [三、实验结果解析（Figure 3 & Table 2）](#三实验结果解析figure-3--table-2)
- [四、从 FlashAttention-1 到 FlashAttention-2 / 3 的工程演进](#四从-flashattention-1-到-flashattention-2--3-的工程演进)

---

## TL;DR（一句话精华）

传统注意力把巨大的 $N \times N$ 打分矩阵 `S` 和权重矩阵 `P` 反复读写于慢速 **HBM 显存** 与高速 **SRAM 片上缓存** 之间，既慢又占 $O(N^2)$ 显存。*FlashAttention* 提出 **IO 感知（IO-Aware）** 的精确注意力算法：通过 **Tiling（分块）** 与 **Online Softmax（在线修正）** 在 SRAM 内一次算出分块结果并直接累加进输出 `O` ，中间 $N \times N$ 矩阵全程不落盘 HBM；反向传播时则仅凭 $O(N)$ 的统计量 $(m, l)$ 现场重算，实现 **零近似误差（Exact Attention）**、**显存降至线性 $O(N)$**、以及 **2~4 倍端到端训练加速**。

---

## 一、时代痛点：为什么标准 Attention 既慢又爆显存？

<div align="center">
  <img src="./assets/03_flashattention/fig1_memory_hierarchy_tiling.png" alt="Figure 1: GPU Memory Hierarchy, FlashAttention Tiling, and GPT-2 Speedup" width="90%" />
</div>

结合原论文 **Figure 1（左）** 的 GPU 存储金字塔（以 A100 40GB 为例）：
- **GPU HBM（显存大货架）**：容量大（`40 GB`），带宽相对较慢（`1.5 TB/s`）；
- **GPU SRAM（片上切菜砧板）**：容量极小（仅 `20 MB`），但带宽快一个数量级（`19 TB/s`）。

标准 Attention 的 3 步执行流程（设 `N = 8192`, `d = 64`）：
1. `S = Q @ K^T` ：`[8192, 64] × [64, 8192] -> [8192, 8192]` → 太大了，SRAM 放不下，**必须写回 HBM**；
2. `P = softmax(S)` ：从 HBM 读出 `[8192, 8192]` 的 `S` 算完 Softmax，**再把 `[8192, 8192]` 的 `P` 写回 HBM**（注：此处的 `P` 是 Attention 内部的词间权重草稿，不是模型顶部的词表选词概率）；
3. `O = P @ V` ：再从 HBM 读回 `P` 和 `V` 相乘，得到 `[8192, 64]` 的 `O` 写回 HBM。

这导致了**显存访问次数高达 $\Omega(Nd + N^2)$**，GPU 算力核心大部分时间都在“干等 HBM 搬菜”；同时为了反向传播算梯度，必须把庞大的 `S` 和 `P` 死死留在 HBM 中，显存占用呈 $O(N^2)$ 爆炸。

---

## 二、核心方法：Tiling（分块）+ Online Softmax + Recomputation

<div align="center">
  <img src="./assets/03_flashattention/alg1_flashattention.png" alt="Algorithm 1: FlashAttention Forward Pass" width="88%" />
</div>

### 2.1 全链路张量维度拆解（从拆散多头到合并多头）

FlashAttention 只替换了“拆散多头之后、合并多头之前”的那一步点积注意力，外部输入输出形状与标准实现 **100% 一致**（以 `Batch=1, seq_len=8192, d_model=512, num_heads=8, d_k=64` 为例）：

1. **拆散多头**：`Q, K, V` 从 `[1, 8192, 512]` 切分为 8 个头 **`[1, 8, 8192, 64]`**。
2. **FlashAttention 分块循环（盯住单头 `[8192, 64]`，切成 `64` 块，每块 `[128, 64]`）**：
   - **外层选定一块 `Q_i` (`[128, 64]`)**：初始化全 `0` 空容器 **`O_i [128, 64]`**（用来累加全句贡献，**不扔**）以及两张统计纸条 **`m_i [128, 1]`**（当前最大值）、**`l_i [128, 1]`**（当前分母总和）。
   - **内层遍历全句所有块 `(K_j, V_j)` (`j = 1..64`)**：把 `[128, 64]` 的 `K_j, V_j` 搬进 SRAM，在片上算出局部打分 `S_ij [128, 128]` 与未归一化权重 `P_tilde [128, 128]`，**立刻乘以 `V_j` 修正累加进同一个 `O_i`**，然后当场擦掉临时草稿 `S_ij` 和 `P_tilde`！
   - **为什么上下文绝对没有拆散？** 因为内层循环让每一块 `Q_i` 都把整句话的 `K_1..K_64` 和 `V_1..V_64` **一块不漏地全部遍历并累加进 `O_i`**，没有砍断任何词与词之间的连线。
   - **内层结束**：`O_i = O_i / l_i` 写回 HBM，64 块拼成 `[8192, 64]`，8 个头合起来得到 **`[1, 8, 8192, 64]`**。
3. **合并多头与后续**：合并回 `[1, 8192, 512]` → 过 `W_O` → `Add & Norm` → `FFN` → 传给下一层，直到最顶部 `Linear + Softmax` 挑出下一个 token。

### 2.2 4 个数字推导 Online Softmax：为什么不用存草稿 `P` 也能零误差？

设 1 个 Query 词对 4 个 Key/Value 词，分 2 块（每块 2 个词）：
- 第 1 块：打分 $S_1 = [1, 3]$ ，$V_1 = [10, 20]$
- 第 2 块：打分 $S_2 = [2, 4]$ ，$V_2 = [30, 40]$

1. **标准答案（一次性看完 4 个词，全局最大值 `m = 4`）**：

$$
O_{\text{标准}} = \frac{e^{-3} \cdot 10 + e^{-1} \cdot 20 + e^{-2} \cdot 30 + 1 \cdot 40}{e^{-3} + e^{-1} + e^{-2} + 1}
$$

2. **FlashAttention 第 1 步（只看第 1 块，局部最大值 `m_cur = 3`）**：

$$
l_{\text{cur}} = e^{-2} + 1, \qquad O_{\text{cur}} = e^{-2} \cdot 10 + 1 \cdot 20
$$

3. **FlashAttention 第 2 步（新来第 2 块，全局最大值更新为 `m_new = max(3, 4) = 4`）**：
   只需给旧的 `l_cur` 和 `O_cur` 乘上修正系数 $e^{m_{\text{cur}} - m_{\text{new}}} = e^{3 - 4} = e^{-1}$ ，旧项 $(e^{-2} + 1) \cdot e^{-1}$ 展开后自动变成 $e^{-3} + e^{-1}$ ！加上第 2 块后再统一除以总分母 `l_new`：

$$
O_{\text{最终}} = \frac{O_{\text{cur}} \cdot e^{-1} + (e^{-2} \cdot 30 + 1 \cdot 40)}{l_{\text{cur}} \cdot e^{-1} + (e^{-2} + 1)} \equiv O_{\text{标准}}
$$

**100% 精确等价，零近似误差！**（注：PyTorch 平时内置的 `F.softmax` 已在底层默默做了“减最大值防溢出”操作，而在手写 FlashAttention 算子时需显式写出）。

### 2.3 反向传播“用重算换显存”

前向计算时丢掉了 `S` 和 `P`，只额外保存了长度仅为 $O(N)$ 的统计量 $(m, l)$ 。反向传播算梯度时，再分块把 `Q, K, V` 搬进 SRAM 现场重算 `S_ij, P_ij` ——虽然浮点计算量（FLOPs）略微增加，但因为彻底消除了海量的 HBM 读写，**反向传播反而更快，显存从 $O(N^2)$ 暴降至 $O(N)$**。

### 2.4 为什么叫 IO-Aware？算子融合与跳过无效块

1. **IO-Aware（盯着“少搬盘子”做优化）**：
   “IO” 指的就是“从 HBM 货架搬数据到 SRAM 砧板”。以序列长度 `N = 8192`、单头维度 `d = 64`、单核心 SRAM 容量 `M = 50,000` 个半精度浮点数为例：
   - **标准 Attention 搬运次数**：$\Theta(Nd + N^2) \approx 8192^2 \approx$ **6700 万次**；
   - **FlashAttention 搬运次数**：$\Theta\left(\frac{N^2 d^2}{M}\right) \approx 6700\text{ 万} \times \frac{64^2}{50,000} \approx$ **550 万次**（直接砍到约 `1/12`！），且论文证明这已是精确注意力的理论最优下界。
2. **算子融合（Kernel Fusion，一条龙做完）**：
   以前 PyTorch 跑 Attention 要分 5 次启动工序：`Matmul → Mask → Dropout → Softmax → Matmul`，每次都要读写一次 HBM；FlashAttention 把这 5 步打包进同一个 CUDA 核函数，进一次 SRAM 一口气做完再输出，彻底免去中间 4 趟搬运，连 Dropout Mask 也不占 HBM 显存。
3. **跳过无效块（Block-Sparse 与因果掩码加速）**：
   在 Decoder 生成任务（Causal Mask）下，棋盘右上角全被 `-∞` 屏蔽。切块后遇到整块全被遮住的区域，FlashAttention 连搬都不搬直接跳过，**白省一半算力与时间**；基于此扩展的 `Block-Sparse FlashAttention` 甚至在 `64K` 超长序列基准（`Path-256`）上拿到了 `63.1%` 的准确率。

---

## 三、实验结果解析（Figure 3 & Table 2）

<div align="center">
  <img src="./assets/03_flashattention/table2_gpt2_speedup.png" alt="Table 2: GPT-2 training speedup with FlashAttention" width="82%" />
</div>

<div align="center">
  <img src="./assets/03_flashattention/fig3_runtime_memory.png" alt="Figure 3: Runtime and Memory Usage across sequence lengths" width="88%" />
</div>

- **端到端训练提速（Table 2）**：在 `8×A100` 上训练 GPT-2（Perplexity 完全一致，证明数学零误差）：`GPT-2 small` 相比 HuggingFace 从 `9.5 days` 缩至 **`2.7 days`（提速 `3.5x`）**，相比深度优化过的 Megatron-LM 仍提速 **`1.7x`**。
- **长序列显存与速度优势（Figure 3）**：在 `128 ~ 2048` 常见长度下比 PyTorch 注意力快 up to **`3x`**，并在长序列下实现高达 **`20x` 的注意力显存节省**，让标准精确注意力首次顺利扩展到 `16K ~ 64K` 超长上下文。
- **为什么号称“线性复杂度”的近似注意力反而打不过 FlashAttention？**
  观察 **Figure 3（左图）** 中的 **Crossover Points（交叉点）**：早期诸多近似注意力（如 Linformer、Performer）虽然理论复杂度降到 $O(N)$ ，但在 `128 ~ 2048` 的常规训练长度下，由于算子零碎、搬运开销大，**实际跑得比标准 Attention 还慢**且精度掉点；而 FlashAttention 零近似误差，从短序列 `128` 起就已经全面领先。

---

## 四、从 FlashAttention-1 到 FlashAttention-2 / 3 的工程演进

1. **FlashAttention-2（Tri Dao, 2023）**：
   - 将内层先累加未归一化 `O_cur`、最后再统一除以总分母（即上面 2.2 节展示的更简形式）落入工程；
   - 调整循环顺序（外层循环改放 `Q_i`、内层循环遍历 `K_j, V_j`），减少跨循环读写 `O_i` 的开销，并在序列长度维度切分并行，吞吐再翻 `2x`。
2. **FlashAttention-3（2024）**：针对 Hopper（H100）GPU 的异步张量核心（WGMMA）与 TMA 异步搬运特性，实现计算与数据搬运完全重叠，支持 FP8 低精度高精度累加。
