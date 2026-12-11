<div align="center">

[← 上一篇：GQA](./06_gqa.md) | [论文精读索引](./README.md) | 下一篇：*Pre-Norm & RMSNorm*（计划中）

</div>

# 07. *Nucleus Sampling*（Top-p 核采样精读与源码对照）

**The Curious Case of Neural Text Degeneration**
Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes, Yejin Choi | [arXiv 1904.09751](https://arxiv.org/pdf/1904.09751) | [官方代码](https://github.com/ari-holtzman/degen) | ICLR 2020 | University of Washington & AI2

> **延伸学习与参考资料**
>
> - **本仓库配套实现与笔记**：[examples/10_decoding_strategies.py](../examples/10_decoding_strategies.py)（`top_p_sample` 手写实现）· [examples/12_poetry_couplet.py](../examples/12_poetry_couplet.py)（唐诗对句实战）· [13_decoding_and_inference.md](../notes/13_decoding_and_inference.md)
> - **关联前期论文**：[06. GQA](./06_gqa.md)

---

## 目录

- [TL;DR（一句话精华）](#tldr一句话精华)
- [一、时代痛点：为什么 Beam Search 会变成“复读机”？](#一时代痛点为什么-beam-search-会变成复读机)
- [二、为什么全词表采样和固定 Top-k 都有缺陷？](#二为什么全词表采样和固定-top-k-都有缺陷)
- [三、核心方法：Top-p（Nucleus Sampling）与防空右移实现](#三核心方法top-pnucleus-sampling与防空右移实现)
- [四、本仓库 PyTorch 源码对照](#四本仓库-pytorch-源码对照)
- [五、实验结果与关键 Q&A（Table 1 & Figure 6）](#五实验结果与关键-qa-table-1--figure-6)
- [六、现代大模型 API 采样参数黄金组合](#六现代大模型-api-采样参数黄金组合)

---

## TL;DR（一句话精华）

在开放式文本生成中，**Greedy / Beam Search** 一味追求局部最高概率，反而导致语言单调并掉进“自我强化”的无限复读循环；而全词表随机采样又会抽中长尾胡言乱语噪声，固定 **Top-k** 也无法同时适应“极度确定”与“高度发散”的语境。本文提出 **Nucleus Sampling（Top-p 核采样）**——每次只保留累计概率刚好达到阈值 `p` 的最小核心词集，**让候选池大小随语境动态伸缩**，一刀切掉长尾噪声并保持类人的语言流畅度与多样性。

---

## 一、时代痛点：为什么 Beam Search 会变成“复读机”？

### 1.1 人类语言不追求“每一步都最高概率”

<div align="center">
  <img src="./assets/07_nucleus_sampling/fig2_human_vs_beam.png" alt="Figure 2: Beam Search vs Human token probability" width="58%" />
</div>

如原论文 **Figure 2** 所示：
- **人类文本（橙色曲线）** 的词元概率像“坐过山车”一样剧烈波动——遇到固定搭配时概率接近 `1.0` ，但隔几步就会出现富有信息量、出人意料的用词（低概率但合理）。
- **Beam Search（蓝色曲线）** 几乎全程贴着 `1.0` 水平线走，结果就是死板地反复输出安全套话，陷入无限复读（例如图左侧的 `...to provide an overview of the current state-of-the-art...`）。

### 1.2 “自我强化”的正反馈循环（Figure 4）

<div align="center">
  <img src="./assets/07_nucleus_sampling/fig4_repetition_loop.png" alt="Figure 4: Repetition positive feedback loop" width="85%" />
</div>

论文在 **Figure 4** 中揭示了一个惊人规律：把 `"I don't know."` 重复输入上下文时，**每多重复一次，模型给下一句继续输出 `"I don't know."` 的概率就会继续上升，直至逼近 `1.0`！** 因为自注意力擅长模仿前文模式，一旦出现两次重复，模型就会误以为“作者意图就是复读”，从而彻底锁死——这也是现代推理引擎引入 `repetition_penalty` 的直接动因。

---

## 二、为什么全词表采样和固定 Top-k 都有缺陷？

<div align="center">
  <img src="./assets/07_nucleus_sampling/fig5_flat_vs_peaked.png" alt="Figure 5: Flat vs Peaked distribution" width="85%" />
</div>

- **全词表纯采样（Pure Sampling）**：词表有数万个词，尾部 4 万多个不相关词虽然单个概率极小，但加起来总概率仍有 `10% ~ 20%`（**不可靠长尾，Unreliable Tail**），长文生成几乎必出乱码。
- **固定 `Top-k` 的两难困境（Figure 5）**：
  - **平坦分布（Flat，如 `"She said, I never ___"`）**：后面有几十个合理动词平分概率，若固定 `k=3` ，大量好词被硬生生砍掉，文本干瘪；
  - **尖锐分布（Peaked，如 `"I ate the pizza while it was still ___"`）**：第 1 名 `hot` 已经占了 `0.8+` 概率，若为了照顾平坦分布把 `k` 设大（如 `k=40`），就会把大量无关噪声硬塞进候选池。

---

## 三、核心方法：Top-p（Nucleus Sampling）与防空右移实现

Top-p 不再限制候选词的个数 `k` ，而是限制 **累计概率质量 `p`**（通常取 `0.9 ~ 0.95`）：给定词分布 $P(x \mid x_{1:i-1})$ ，按概率从高到低排序，找到满足累计概率大于等于 `p` 的最小词集 $V^{(p)}$ （即“核”，Nucleus）：

$$
\sum_{x \in V^{(p)}} P(x \mid x_{1:i-1}) \ge p
$$

将 $V^{(p)}$ 之外的所有长尾词概率直接置为 `0` ，核内重新归一化后再做随机采样。

- **确定语境**（如 `hot` 占 `0.95 > 0.9`）：候选池自动收缩为仅有 `1` 个词；
- **发散语境**（几十个合理词平分概率）：候选池自动放大到几十个词。

---

## 四、本仓库 PyTorch 源码对照

在本仓库 [examples/10_decoding_strategies.py](../examples/10_decoding_strategies.py) 中，我们手写了 `top_p_sample` 并在 [examples/12_poetry_couplet.py](../examples/12_poetry_couplet.py) 中用它为未学过的自创上句对诗。

这里有一个极关键的 **“右移防空”工程细节**：假设 `top_p = 0.9` ，而第 1 名候选词概率已经达到 `0.96` ；如果直接按 `cumulative_probs > 0.9` 屏蔽，连第 1 名都会被一起删掉导致全 `0` 报错！因此必须将屏蔽掩码向右移动一位（`mask[..., 1:] = mask[..., :-1]` 且 `mask[..., 0] = False`），保证**核内永远至少保留概率最高的那 1 个词**：

```python
sorted_probs, sorted_indices = torch.sort(probs, descending=True, dim=-1)
cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

# 找出累计概率超过 top_p 的位置，并整体右移一位以防第 1 名单独超标时被全删
sorted_indices_to_remove = cumulative_probs > top_p
sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
sorted_indices_to_remove[..., 0] = False
```

---

## 五、实验结果与关键 Q&A（Table 1 & Figure 6）

<div align="center">
  <img src="./assets/07_nucleus_sampling/table1_main_results.png" alt="Table 1: Main results comparing decoding methods" width="88%" />
</div>

<div align="center">
  <img src="./assets/07_nucleus_sampling/fig6_perplexities.png" alt="Figure 6: Perplexities vs Human target" width="88%" />
</div>

- **二维评价靶心（Table 1 & Figure 6）**：论文同时看 **Perplexity（流畅度）** 与 **Self-BLEU4（多样性，越低越丰富）**，并以 **Human 人类文本（`PPL = 12.38`, `Self-BLEU4 = 0.31`, `Repetition = 0.28%`）** 作为黄金靶心：
  - `Greedy` / `Beam (b=16)` 的 PPL 低至 `1.50 / 1.48`（严重低于人类，死板），重复率却高达 `73.66% / 28.94%`！
  - `Pure Sampling` 重复率极低（`0.22%`），但 PPL 飙升到 `22.73`（语无伦次）。
  - **`Nucleus p=0.95`**：`PPL = 13.13` 、`Self-BLEU4 = 0.32` 、`Repetition = 0.36%` ，在人机联合评估 **HUSE** 上拿到全场最高分 **`0.97`** ，最接近人类真实写作分布。
- **Q：Temperature（温度）和 `Top-p` 为什么总是一起用？**
  - 单独降低 Temperature（$T < 1$ ）虽能压低长尾，但长尾依然存在且整体分布被压扁；工业界标准做法是**先用 `Top-p` 彻底切除长尾噪声，再用 `Temperature`（如 `0.6 ~ 0.8`）调节核内部这几个合理候选词的尖锐程度**。

---

## 六、现代大模型 API 采样参数黄金组合

今天我们在调用 OpenAI / DeepSeek / Qwen 等大模型接口时，最常用的 3 个参数正是本篇论文思想的直接工程落地：

| 参数 | 典型默认值 | 职责分工 |
| :--- | :---: | :--- |
| **`top_p`** | `0.85 ~ 0.95` | **划定安全边界**：动态切掉不靠谱的长尾噪声词 |
| **`temperature`** | `0.6 ~ 0.8`（代码/数学取 `0.0 ~ 0.2`） | **调节创造力**：控制核内高概率词与次高概率词的差距 |
| **`repetition_penalty` / `presence_penalty`** | `1.05 ~ 1.15` | **打破正反馈锁死**：对已出现过的词降权，抑制复读机现象 |
