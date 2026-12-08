# 03. Self-Attention（缩放点积自注意力）学习笔记

> **返回导航**：[README.md](../README.md) | **配套代码**：[examples/03_self_attention.py](../examples/03_self_attention.py) | **上一篇**：[02. Positional Encoding](./02_positional_encoding.md) | **下一篇**：[04. Multi-Head Attention](./04_multi_head_attention.md)

---

## 1. 前言与核心动机

经过 Embedding 和 Positional Encoding 后，每个词都已经有了包含“词义 + 位置”的向量。但此时每个词还是“各看各的”，彼此之间没有交流——比如“苹果很好吃，**它**很甜”里的“它”，需要知道自己指代的是前面的“苹果”。

**自注意力机制（Self-Attention）** 的作用，就是让句子里的每个词都能“环顾四周”，根据相关性去汇总其他词的信息。

> [!TIP]
> **一句话直觉：去图书馆查书（`Q / K / V` 类比）**
> - **Query（`Q`，查询）**：你手里的问题（共有 `L_q` 个问题）。
> - **Key（`K`，键）**：书架上每本书的**封面标签**（共有 `L_k` 本书）。
> - **Value（`V`，值）**：书架上每本书的**正文内容**（对应 `L_k` 本书）。
>
> 注意力计算的过程就是：**拿你的问题 `Q` 去和每本书的标签 `K` 比对相似度，算出关注比例，最后按比例混合各本书的正文内容 `V` 作为答案。**

---

## 2. 维度对齐：为什么是这几个形状？

结合 [examples/03_self_attention.py](../examples/03_self_attention.py) 的输入参数：
- `query`: `(B, L_q, d_k)`
- `key`: `(B, L_k, d_k)`
- `value`: `(B, L_k, d_v)`

刚接触时最容易疑惑：**为什么 `query` 和 `key` 的最后一维都是 `d_k`，而 `key` 和 `value` 的序列长度都是 `L_k`？**

### ① 为什么 `query` 和 `key` 的最后一维必须都是 `d_k`？
因为第一步要拿 **问题 `Q`** 和 **封面标签 `K`** 做**点积**来算相似度。两个向量做点积，特征维度必须完全一致才能逐项相乘再相加：

$$(L_q, \mathbf{d_k}) \times (\mathbf{d_k}, L_k) \longrightarrow (L_q, L_k)$$

### ② 为什么 `key` 和 `value` 的序列长度必须都是 `L_k`？
因为 `K` 和 `V` 是**一一对应的键值对**——书架上有多少个封面标签（`L_k` 本书），就必然有多少份对应的正文内容（`L_k` 份内容）。算出对这 `L_k` 本书的注意力权重后，必须能一一对应地乘到 `V` 上做加权求和：

$$(L_q, \mathbf{L_k}) \times (\mathbf{L_k}, d_v) \longrightarrow (L_q, d_v)$$

### ③ 为什么 `L_q != L_k`、`d_k != d_v` 是允许的？
- **`L_q` 与 `L_k` 可不同**：自注意力（自己查自己）时 `L_q == L_k`；但如果是交叉注意力（Cross-Attention，比如用英文词去查中文原句），两句话长度不同，`L_q` 和 `L_k` 就不相等。分开命名可以让同一个函数通吃两种场景。
- **`d_k` 与 `d_v` 可不同**：`d_k` 是“封面标签”的维度（用来算匹配度），`d_v` 是“正文内容”的维度（决定最终输出向量长度），两者互不影响（标准 Transformer 中通常设 `d_k == d_v`）。

---

## 3. 核心公式与 4 步计算拆解

原始论文中的缩放点积注意力（Scaled Dot-Product Attention）公式为：

$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$$

对应代码里的 4 个步骤与维度流转：

| 步骤 | 代码操作 | 维度变化 | 作用说明 |
| :--- | :--- | :--- | :--- |
| **Step 1：打分并缩放** | `scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)` | `(B, L_q, d_k) × (B, d_k, L_k) → (B, L_q, L_k)` | 计算每个 `Q` 对每个 `K` 的相似度，并除以 `sqrt(d_k)` 防止分数过大导致 Softmax 梯度消失 |
| **Step 2：应用 Mask** | `scores = scores.masked_fill(mask == 0, float('-inf'))` | `(B, L_q, L_k)`（不变） | 把不该看的位置（如 Padding 或未来词）设为 `-inf` |
| **Step 3：Softmax 归一化** | `attention_weights = F.softmax(scores, dim=-1)` | `(B, L_q, L_k)`（不变） | 把分数转成加起来等于 `1` 的百分比权重；`-inf` 经过指数运算自动变为 `0` |
| **Step 4：加权求和** | `output = torch.matmul(attention_weights, value)` | `(B, L_q, L_k) × (B, L_k, d_v) → (B, L_q, d_v)` | 按注意力比例混合 `V` 的内容，得到最终融合特征 |

### 手算小例子（`B=1, L_q=2, L_k=3, d_k=4, d_v=4`）
假设有 2 个问题（`Q1, Q2`）去查 3 本书（`K1, K2, K3`，对应内容 `V1, V2, V3`），且 **Mask 禁止 `Q1` 看 `K3`**：
1. **打分并除以 `sqrt(4) = 2`**：`Q1` 得分 `[0.5, 0.5, 0.5]`；`Q2` 得分 `[0.5, 1.0, 0.0]`。
2. **Mask 遮罩**：`Q1` 的第 3 项被改写为 `-inf` → `[0.5, 0.5, -inf]`。
3. **Softmax 变权重**：
   - `Q1` → `[0.500, 0.500, 0.000]`（`K3` 权重彻底清零，注意力平均分给 `K1` 和 `K2`）；
   - `Q2` → `[0.307, 0.506, 0.186]`（`K2` 分最高，分到最多注意力）。
4. **加权求和**：`Q1` 输出 = `0.5 * V1 + 0.5 * V2 + 0 * V3`，完美屏蔽了 `V3` 的信息。

> [!NOTE]
> **数学深挖：为什么缩放因子偏偏是 $\sqrt{d_k}$（而不是 $d_k$ 或其他常数）？**
> 假设查询向量 $q$ 和键向量 $k$ 的每个分量相互独立，且均满足**均值为 $0$、方差为 $1$**。那么做点积 $q \cdot k = \sum_{i=1}^{d_k} q_i k_i$ 时：
> - 每一项 $q_i k_i$ 的均值为 $0$、方差为 $1$；
> - $d_k$ 项累加后，点积结果的均值依然为 $0$，但**方差会线性膨胀为 $d_k$**（标准差变为 $\sqrt{d_k}$）！
> - 当 $d_k = 64$（甚至 $128$）时，点积数值动辄达到 $\pm 15$ 以上，送入 Softmax 后最大值接近 `1`、其余全接近 `0`，落入**导数几乎为 `0` 的饱和死区（梯度消失）**。除以标准差 $\sqrt{d_k}$，恰好能把点积的方差重新拉回 **`1`**，确保无论 $d_k$ 多大，Softmax 始终工作在梯度充沛的平滑区间！
>
> **工程细节提醒**：代码中 `torch.sqrt(torch.tensor(d_k, dtype=torch.float32))` 每次调用都会在 CPU 上新建一个张量，如果模型放到 GPU/MPS 上运行容易报设备不一致错误。实际工程中建议直接导入 `math`，写成 `math.sqrt(d_k)`。

---

## 4. 工程实践：PyTorch 原生支持与 Flash Attention 加速

### 4.1 手写版 vs PyTorch 原生 `F.scaled_dot_product_attention()`
从 PyTorch 2.0 开始，官方已经将上述计算内置为 `F.scaled_dot_product_attention(query, key, value, attn_mask=mask)`，数学结果与手写版完全一致。

- **手写版的价值**：学习阶段能看清每一步维度变化，并且能返回 `attention_weights` 用于可视化分析。
- **官方版的价值**：在底层自动调度 **Flash Attention** 等加速后端，**不返回** `attention_weights`，速度更快且极省显存。

### 4.2 Flash Attention 为什么既快又省显存？
可以把 GPU 想象成一座工厂：
- **显存（HBM）**：大仓库，容量大但搬运数据很慢；
- **片上缓存（SRAM）**：工人面前的极速工作台，容量小但读写极快。

**普通手写版的痛点**：每算一步都要把巨大的 `L × L` 中间矩阵搬回显存存起来再搬回来，长文本时显存占用高达 `O(L²)`，且大量时间花在数据搬运上。

**Flash Attention 的核心优化（分块计算 + 不落盘）**：把 `Q, K, V` 切成小块搬上极速工作台后，**一口气算完点积、Softmax 和加权求和**，自始至终不把 `L × L` 权重矩阵写回显存，只写回最终 `output`，显存占用降为 `O(L)`，速度提升数倍。

### 4.3 市面主流 Flash Attention 加速生态

| 方案名称 | 定位与特点 | 常见适用场景 |
| :--- | :--- | :--- |
| **`flash-attn` (v1 / v2 / v3)** | Tri Dao 团队出品的工业标准；v2 最普及，v3 针对 H100/H800 深度优化 | NVIDIA 显卡上的大模型预训练、微调（如 `attn_implementation="flash_attention_2"`） |
| **PyTorch SDPA** | `F.scaled_dot_product_attention`，PyTorch 2.0+ 内置智能路由，自动选最优后端（CPU/Mac 自动兜底） | 日常 PyTorch 开发、跨平台调试 |
| **xFormers** | Meta 出品的早期加速库 | 兼容老旧 NVIDIA 显卡（如 V100/T4）及文生图模型 |
| **FlexAttention** | PyTorch 2.5+ 新增，用几行 Python 定义复杂 Mask 并自动编译加速 | 自定义稀疏注意力、多文档拼接隔离等复杂 Mask |
| **PagedAttention / FlashInfer** | 把 Flash Attention 与操作系统内存分页结合优化 KV Cache | 大模型高并发推理部署（vLLM、SGLang 等框架底层） |
| **Ring Attention** | 多卡接力分块计算注意力 | 几十万~上百万 Token 的超长文本多卡训练 |

---

## 5. 总结与延伸思考

* **本节核心**：缩放点积注意力通过 `Q, K, V` 的矩阵运算，让序列中任意两个位置的词都能直接交互，并用 `1 / sqrt(d_k)` 保证训练时的数值稳定性。
* **延伸思考**：单组 `(Q, K, V)` 一次只能从一种角度去关注上下文（比如只关注语法关系，就容易忽略指代关系）。为了让模型同时捕捉多种不同维度的语义关联，下一节我们将学习 **Multi-Head Attention（多头注意力机制）**。
