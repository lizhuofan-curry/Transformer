# 12. Linear + Softmax 输出层与权重绑定（Weight Tying）学习笔记

> **返回导航**：[README.md](../README.md) | **配套代码**：[src/transformer_course/transformer.py](../src/transformer_course/transformer.py) | **上一篇**：[11. Transformer Decoder](./11_decoder.md) | **下一篇**：[13. 解码策略与推理优化](./13_decoding_and_inference.md)

---

## 1. 前言与核心动机：连续向量怎么变成具体的“词”？

在第 11 章中，目标序列经过 `N = 6` 层 `TransformerDecoder` 处理后，输出了一个形状为 `(B, S_tgt, d_model)` 的张量。对于每一个目标位置，我们手里拿着的是一个 **512 维的连续浮点数向量**——它浓缩了“这个位置应该生成什么词”的全部上下文语义，就像你脑海里构思好的“作文腹稿”。

但最终我们需要模型吐出的是词表里的一个具体词（例如 `"love"`、`"learning"` 或结束符 `<EOS>`）。**`Linear + Softmax` 输出层**干的就是把“脑海腹稿”落笔成“词表选词概率”的最后临门一脚：

```text
Decoder 最终隐藏状态 h: (B, S_tgt, d_model=512)
        │
        ▼  【第一步】Linear 线性投影层 (512 -> vocab_size=32000, bias=False)
           本质：拿 h 与词表中 32000 个候选词模板逐一做点积打分
        │
原始打分 Logits: (B, S_tgt, vocab_size=32000)   ← 未归一化，可正可负
        │
        ├──► 训练阶段：直接送入 nn.CrossEntropyLoss (内部合并 log_softmax + nll_loss)
        │
        ▼  【第二步】推理阶段：手动调用 Softmax 归一化
概率分布 Probs:  (B, S_tgt, vocab_size=32000)   ← 所有候选词概率非负且和为 1
        │
        ▼  【第三步】取最后一步 probs[:, -1, :] 交由解码策略选出下一个词
```

---

## 2. 两步核心数学原理与手算直觉

### 2.1 第一步：Linear 层 —— 从语义空间投影到词表空间

线性输出层的计算公式为（开启权重绑定时通常省略偏置 $b$）：

$$\text{logits} = h W^T$$

- $h \in \mathbb{R}^{d_{\text{model}}}$：当前位置的 512 维解码语义向量；
- $W \in \mathbb{R}^{V \times d_{\text{model}}}$：输出层权重矩阵（例如 $32000 \times 512$），它的**第 $j$ 行就是一个 512 维的“候选词模板向量”**；
- $\text{logits} \in \mathbb{R}^{V}$：$h$ 与所有 32000 个词模板做点积得到的相似度原始打分——点积越大，说明当前语义与该词越契合。

### 2.2 第二步：Softmax —— 从“原始打分”到“概率分布”

$$\text{Softmax}(z_i) = P(w_i \mid w_{<i}, x) = \frac{e^{z_i}}{\sum_{j=1}^{V} e^{z_j}}$$

拿一个 5 词迷你词表手算看直觉：
- 原始打分 `logits`：`[2.1, 5.3, 0.8, -1.2, -0.5]`
- 取指数 $e^{z_i}$：`[8.17, 200.34, 2.23, 0.30, 0.61]`（总和 `211.65`）
- 归一化概率 `probs`：**`[0.039, 0.947, 0.011, 0.001, 0.003]`**

可以看到 Softmax 的两个关键特性：
1. **保持单调排序**：打分最高的第 2 个词（`5.3`）概率依然最高；
2. **指数级放大差距（赢家通吃）**：原本 `5.3` 只比 `2.1` 高 `3.2` 分，经过指数变换后概率直接占到了 **94.7%**。

---

## 3. 核心防坑铁律：为什么训练时模型末尾绝对不加 Softmax？

在标准实现 `TransformerOutputLayer` 中，`forward` **只返回线性投影后的 `logits`，绝不手动调用 `softmax`**：

```python
class TransformerOutputLayer(nn.Module):
    def __init__(self, d_model, vocab_size, shared_embedding_weight=None):
        super().__init__()
        # bias=False：与 Embedding 层结构严格对齐，同时减少冗余参数
        self.projection = nn.Linear(d_model, vocab_size, bias=False)
        if shared_embedding_weight is not None:
            # 权重绑定 (Weight Tying)：共享同一个 Parameter 对象，反向传播同步更新
            self.projection.weight = shared_embedding_weight

    def forward(self, x):
        # (B, S_tgt, d_model) -> (B, S_tgt, vocab_size) 原始未归一化打分 logits
        return self.projection(x)
```

| 运行阶段 | 模型 / 外部是否手动调 `softmax`？ | 底层原因 |
| :---: | :---: | :--- |
| **训练时** | ❌ **绝对不要手动加** | `nn.CrossEntropyLoss` 要求输入**原始 `logits`**，它内部会自动把 `log_softmax` 和 `nll_loss` 合并计算 |
| **推理时** | ✅ **按需手动调用** | 若需获取真实概率分布（如 Top-p 核采样、`multinomial` 采样），需对 `logits[:, -1, :]` 手动调 `torch.softmax`（纯贪心 `argmax` 甚至可以直接对 `logits` 取最大值） |

### 数值稳定性揭秘
如果训练时画蛇添足，先手动 `probs = torch.softmax(logits)` 再算 `-torch.log(probs)`，一旦某个负分 logit 低至 `-100.0`（而正分高达 `100.0`）：
- 在 FP32 浮点数精度下，$e^{-100}$ 除以分母 $e^{100}$ 会**直接下溢成精确的 `0.0`**；
- 紧接着求 $-\log(0.0)$ 就会爆出 **`inf` / `NaN`**，瞬间毁掉整轮训练！
- 而 PyTorch 内部的 `log_softmax` 利用数学恒等式 $\log \frac{e^{z_i}}{\sum_j e^{z_j}} = (z_i - m) - \log \sum_j e^{z_j - m}$（其中 $m = \max_j z_j$ 为当前行最大值），在指数运算前先减去最大值，从根源上杜绝了 `exp` 上溢与 `log(0)` 下溢。

---

## 4. 权重绑定（Weight Tying）：一行代码立省数千万参数

仔细观察模型的一头一尾，你会发现一个极其对称的几何事实：

| 模块位置 | 功能方向 | PyTorch 层定义 | `.weight` 矩阵形状 |
| :--- | :--- | :--- | :---: |
| **输入 Embedding 层** | 把“词 ID”查表变成“512 维语义向量” | `nn.Embedding(V, d_model)` | **`(V, d_model)`** |
| **输出 Linear 投影层** | 把“512 维语义向量”点积变回“词表得分” | `nn.Linear(d_model, V, bias=False)` | **`(V, d_model)`** |

> [!TIP]
> **注意 PyTorch `nn.Linear(in_features, out_features)` 的权重存储惯例**：
> `nn.Linear(512, 32000)` 内部存储的 `.weight` 形状不是 `(512, 32000)`，而是转置后的 **`(32000, 512)`**（前向计算执行 $h W^T$）！这恰好与 `nn.Embedding(32000, 512).weight` 的形状**一模一样，连转置都不需要**！

因此，只需一行赋值代码即可让两层共享同一个 `nn.Parameter` 内存对象：

```python
self.output_layer.projection.weight = self.decoder.token_embedding.weight
```

### Weight Tying 的三大收益与两种共享粒度
1. **立省海量显存与参数**：以 $V = 32000, d_{\text{model}} = 512$ 为例，单张词表矩阵就是 $16,384,000$（约 **1638 万**）参数。绑定后直接省掉整整一张输出矩阵！
2. **输入与输出语义空间严格对齐**：一个词在输入端代表什么方向，在输出端预测时就朝同一个方向打高分。
3. **加速低频词收敛（隐式正则化）**：生僻词哪怕很少作为输入出现，只要在任意位置的分类分母里参与了输出层梯度计算，它的词向量就能同步得到更新。
4. **双重共享 vs 三重共享**：
   - **双重共享**（源语言与目标语言词表独立，或 GPT / LLaMA 等 Decoder-only 模型）：共享 `Decoder Embedding` 与 `Output Linear`；
   - **三重共享**（原论文英德 BPE 共用同一套子词词表时）：`Encoder Embedding`、`Decoder Embedding` 与 `Output Linear` 三处共用同一张 `(V, d_model)` 权重表！

---

## 5. 总结与延伸思考

- **本节核心**：`TransformerOutputLayer` 通过无偏置线性层完成 `d_model -> vocab_size` 的词表打分投影，配合 **Weight Tying** 与输入 Embedding 共享矩阵，并在训练与推理阶段严格区分 `logits` 与 `Softmax` 的调用边界。
- **下一章预告**：拿到了词表上 32000 个词的概率分布后，推理时究竟该怎么选词？每次都无脑选第一名（贪心搜索）为什么会陷入复读机死循环？现代大模型标配的 **Beam Search、Temperature、Top-p 核采样、KV Cache 与 GQA** 又是如何协同工作的？下一章我们一次性全部跑通！
