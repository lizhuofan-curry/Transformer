# 06. Add & Norm（残差连接与层归一化）学习笔记

> **返回导航**：[README.md](../README.md) | **配套代码**：[examples/06_add_Norm.py](../examples/06_add_Norm.py) | **上一篇**：[05. Padding Mask](./05_padding_mask.md) | **下一篇**：[07. Feed-Forward Network](./07_ffn.md)

---

## 1. 前言与核心动机

在搭好 Multi-Head Attention（多头注意力）和 Feed-Forward Network（前馈网络）等“计算核心”后，如果只是把这些层直接一层层堆叠起来，深层神经网络在训练时几乎一定会遇到两个致命问题：

1. **梯度消失与网络退化（需要 Add / 残差连接）**：
   随着层数加深，反向传播的梯度在经过多层矩阵乘法和非线性激活后容易不断衰减，导致浅层参数几乎学不动；或者模型哪怕能收敛，深层网络的训练误差反而比浅层更高。**残差连接**（Residual Connection）通过一条直接相连的“**信息高速公路**”，把输入 `x` 直接加到子层输出上（即 `x + Sublayer(x)`）。在反向传播时，梯度可以直接沿着这条恒等映射支路无损回传，确保浅层也能稳定获得梯度信号。
2. **激活值分布漂移与数值爆炸（需要 Norm / 层归一化）**：
   残差相加以及多层线性变换会让隐藏层张量的数值尺度和分布不断发生变化（Internal Covariate Shift）。如果某些维度数值过大，后续的 `softmax` 会饱和、梯度会剧烈震荡甚至变成 `NaN`。**层归一化**（Layer Normalization）在每个 Token 的特征维度 `d_model` 内部，把向量拉回均值为 `0`、方差为 `1` 的标准分布（再通过可学习的缩放参数 $\gamma$ 和平移参数 $\beta$ 恢复表达能力），从而稳住每一层的数值分布，让训练收敛更快、更稳定。

> [!TIP]
> **一句话直觉**：**Add**（残差连接）是“保留底稿 + 增量修改”，保证梯度和原始语义不丢失；**Norm**（层归一化）是“每做完一道工序就重新校准一次刻度”，防止数值越滚越大或越滚越小。

---

## 2. PyTorch 基础核心：`nn.Module` 与 `super().__init__()`

在 [examples/06_add_Norm.py](../examples/06_add_Norm.py) 中，无论是 `AddNorm` 还是 `PreNormAddNorm`，都遵循了 PyTorch 自定义网络层的标准写法：

```python
class AddNorm(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
```

很多初学者会好奇：为什么必须继承 `nn.Module`，又为什么第一行一定要写 `super().__init__()`？

### ① 继承 `nn.Module` 的 5 项核心作用

`nn.Module` 是 PyTorch 所有神经网络层和模型的基类，继承它能自动获得以下 5 项基础设施能力：

1. **自动参数追踪与注册**：自动收集你在 `__init__` 中挂载的子模块（如 `self.layer_norm`）和 `nn.Parameter`，调用 `model.parameters()` 就能把所有可学习权重交给优化器（如 `AdamW`）更新。
2. **统一设备与精度迁移**：支持一行代码 `model.to("cuda")` 或 `model.half()`，递归地把内部所有子层参数和缓冲区（`buffer`）一起搬到 GPU 或转换数据类型。
3. **训练 / 推理模式一键切换**：调用 `model.train()` 或 `model.eval()` 时，会自动递归通知内部的 `nn.Dropout`、`nn.BatchNorm` 等层切换行为（例如 `Dropout` 在训练时随机置零，推理时自动关闭）。
4. **模型保存与加载**：直接支持 `model.state_dict()` 导出和 `load_state_dict()` 恢复，方便保存 checkpoint 与部署推理。
5. **标准前向传播钩子机制**：通过实现 `forward()`，外部调用 `add_norm(x, ...)` 时会自动触发 `__call__`，在执行 `forward()` 前后挂载 PyTorch 的梯度追踪、Hook 回调等底层机制（因此永远用 `layer(x)` 而不是直接调用 `layer.forward(x)`）。

### ② `super().__init__()` 的作用

`super().__init__()` 会调用父类 `nn.Module` 的初始化方法，在当前对象实例上创建内部字典（如 `_parameters`、`_modules`、`_buffers`）。

**如果不写 `super().__init__()` 会怎样？**
当你执行 `self.layer_norm = nn.LayerNorm(d_model)` 时，PyTorch 重写了 `__setattr__` 来拦截属性赋值并把子层注册到 `_modules` 字典中；如果父类还没初始化，`_modules` 根本不存在，程序会直接抛出 `AttributeError: cannot assign module before Module.__init__() call` 报错。

---

## 3. Post-Norm vs Pre-Norm 深度对比

残差连接与层归一化的组合顺序看似只是“先加还是先归一化”的微小差异，实际上深刻影响了深层 Transformer 的训练稳定性。结合 [examples/06_add_Norm.py](../examples/06_add_Norm.py) 中的两份实现，我们来做完整对比。

### ① 公式与代码对照

| 对比维度 | Post-Norm（原始论文写法） | Pre-Norm（现代大模型主流） |
| :--- | :--- | :--- |
| **对应实现类** | `AddNorm` | `PreNormAddNorm` |
| **数学公式** | $y = \text{LayerNorm}(x + \text{Dropout}(\text{Sublayer}(x)))$ | $y = x + \text{Dropout}(\text{Sublayer}(\text{LayerNorm}(x)))$ |
| **执行流程** | 先算子层 $\rightarrow$ Dropout $\rightarrow$ 残差相加 $\rightarrow$ **最后归一化** | **先归一化** $\rightarrow$ 再算子层 $\rightarrow$ Dropout $\rightarrow$ 残差相加 |
| **直觉理解** | 先把新旧信息揉在一起，再统一做一次规范化 | 主干道保持“纯净无阻碍”，只把校准后的副本送进子层加工 |
| **核心优点** | 每一层输出都被强行拉回标准正态分布，表征能力强，浅层网络（如 6 层）在充分调参后上限略高 | **主干残差通路完全无阻挡**，梯度可以直通底层，训练极其稳定，往往无需复杂的 Warmup 即可收敛，适合几十上百层的深层网络 |
| **核心缺点** | 主干残差路径被 `LayerNorm` 打断，深层时容易出现梯度不稳定，**高度依赖 Learning Rate Warmup（学习率预热）** | 随层数增加，主干道上的方差会逐渐累积放大，深层网络末端可能存在一定的表征退化（通常在最后一个 Block 后再补一次额外的 `LayerNorm`） |
| **代表模型** | 原始 Transformer（2017）、BERT | GPT-2 / GPT-3、LLaMA、Qwen、DeepSeek 等现代大模型 |

### ② 高频实战坑：为什么 Pre-Norm 必须传 `sublayer` 函数而不是 `sublayer_output`？

观察 [examples/06_add_Norm.py](../examples/06_add_Norm.py) 中两个类的 `forward` 签名，你会发现一个非常关键的接口差异：

* **Post-Norm**（`AddNorm`）：接收的是已经算好的张量 `sublayer_output: torch.Tensor`

```python
def forward(self, x: torch.Tensor, sublayer_output: torch.Tensor) -> torch.Tensor:
    return self.layer_norm(x + self.dropout(sublayer_output))
```

* **Pre-Norm**（`PreNormAddNorm`）：接收的是可调用的子层函数或模块 `sublayer`

```python
def forward(self, x: torch.Tensor, sublayer) -> torch.Tensor:
    return x + self.dropout(sublayer(self.layer_norm(x)))
```

**为什么 Pre-Norm 不能传 `sublayer_output`？**
因为执行顺序完全不同：
1. 在 **Post-Norm** 中，`Sublayer(x)` 的输入是**原始的 `x`**。调用方完全可以先算好 `sublayer_output = attn(x, ...)`，再把结果传给 `AddNorm` 与 `x` 相加并做 `LayerNorm`。
2. 在 **Pre-Norm** 中，`Sublayer` 必须吃进去的是**归一化之后的 `self.layer_norm(x)`**，而不是原始的 `x`！如果在进入 `PreNormAddNorm` 之前就已经算好了 `sublayer_output`，那就等于用未归一化的 `x` 算完了子层，彻底失去了 Pre-Norm 的意义。因此必须把子层本身（如 `lambda norm_x: self.attn(norm_x, norm_x, norm_x, mask)` 或 `self.ffn`）作为回调传进去，让 `PreNormAddNorm` 先完成 `self.layer_norm(x)`，再调用 `sublayer(...)`。

> [!NOTE]
> 在工程实践中（如 PyTorch 官方或 LLaMA 源码），为了避免传 `lambda` 闭包带来的额外封装，更常见的写法是直接把 `x = x + self.dropout(self.attn(self.norm1(x), ...))` 写在 EncoderLayer / DecoderLayer 的 `forward` 里面。把 `PreNormAddNorm` 单独抽成模块并用 `sublayer` 参数，主要是为了清晰展示它与 `AddNorm` 在计算顺序上的本质区别。

---

## 4. BatchNorm vs LayerNorm 区别与适用场景对比

归一化（Normalization）的本质都是计算均值和方差并做标准化：

$$
\hat{z} = \frac{z - \mu}{\sqrt{\sigma^2 + \epsilon}} \cdot \gamma + \beta
$$

但 **BatchNorm**（BN）和 **LayerNorm**（LN）在**归一化方向**（即沿着哪个维度求均值 $\mu$ 和方差 $\sigma^2$ ）上截然不同。

### ① 切分方向图解：跨样本 vs 单 Token 内部

假设输入张量形状为 `(B, L, d_model)`，其中 `B` 是 Batch Size（样本数），`L` 是序列长度，`d_model` 是特征维度：

```text
张量形状: [B, L, d_model]  (例如 B=2 个句子, L=3 个词, d_model=4 维特征)

【1. BatchNorm (BN)】：跨样本、跨位置，针对“单个特征通道”求均值方差
  对第 k 个特征通道，把 Batch 里所有句子的所有词都混在一起算统计量：
  (样本0, 词0, 特征k), (样本0, 词1, 特征k), ..., (样本1, 词2, 特征k)  ──► 算出 1 个 μ_k, σ_k
  特点：横向跨样本（依赖 B），每个特征通道共享一组统计量。

【2. LayerNorm (LN)】：单样本、单 Token 内部，针对“整条特征向量”求均值方差
  对样本 b 的第 t 个词，只拿它自己的 d_model 个特征算统计量：
  (样本b, 词t, 特征0), (样本b, 词t, 特征1), ..., (样本b, 词t, 特征d-1)  ──► 算出 1 个 μ_{b,t}, σ_{b,t}
  特点：纵向单 Token 独立（完全不依赖 B 和其他词），每个词自己归一化自己。
```

### ② 核心差异与 NLP 场景为何必选 LayerNorm

| 对比项目 | BatchNorm（批归一化） | LayerNorm（层归一化） |
| :--- | :--- | :--- |
| **统计维度** | 在 `(B, L)` 维度上统计（跨样本、同通道） | 在 `d_model` 维度上统计（单 Token 内部、跨通道） |
| **对 Batch Size 的敏感度** | **高度敏感**。当 `B` 很小时（大模型显存受限常见 `B=1` 或 `B=2`），统计出的均值和方差噪声极大，效果严重恶化 | **完全无关**。哪怕 `B=1` 也能稳定算出精确的均值和方差 |
| **对变长序列与 `<PAD>` 的影响** | **极不友好**。同一个 Batch 里不同句子长度不一，末尾大量 `<PAD>` 的值会混入全局均值方差，污染有效词的统计结果 | **天然免疫**。每个 Token 各自独立归一化，句子 1 末尾的 `<PAD>` 绝对不会影响句子 2 或前面有效词的均值方差 |
| **训练与推理一致性** | 训练时用当前 Batch 统计量，推理时需维护全局滑动平均（`running_mean` / `running_var`），逻辑较复杂 | 训练和推理计算方式**完全一致**，无需维护滑动统计量，更适合自回归逐词生成 |
| **典型适用领域** | **CV（计算机视觉）**：图像像素通道在空间上分布较均匀，且 Batch Size 通常较大 | **NLP / 大语言模型 / Transformer**：变长文本、小 Batch、存在 `<PAD>`、自回归推理 |

---

## 5. 总结与延伸思考

* **本节核心**：
  1. `Add`（残差连接）通过 `x + ...` 打通梯度回传的直连路径，防止深层网络退化；`Norm`（层归一化）在每个 Token 的 `d_model` 维度上稳定数值分布。
  2. 继承 `nn.Module` 并调用 `super().__init__()` 是 PyTorch 自动追踪参数、切换训练/推理模式、迁移设备的基石。
  3. **Post-Norm** 先残差相加再归一化，**Pre-Norm** 先归一化再进子层（因此必须传入 `sublayer` 函数而非预先算好的 `sublayer_output`）；现代深层大模型普遍采用 Pre-Norm 以换取极高的训练稳定性。
  4. **LayerNorm** 沿着单个 Token 的特征维度独立归一化，对 Batch Size 大小和变长 `<PAD>` 均不敏感，是 Transformer 的标准配置。

* **延伸思考（为什么现代大模型常用 RMSNorm 替代 LayerNorm？）**：
  在 LLaMA、Qwen、Gemma 等现代大语言模型中，标准的 `LayerNorm` 几乎都被换成了 **RMSNorm**（Root Mean Square Layer Normalization，均方根归一化）。原因很简单：研究发现 LayerNorm 中“减去均值 $\mu$ （中心化）”对模型效果贡献很小，真正起决定作用的是“除以方差缩放（保持尺度不变）”。于是 RMSNorm 直接省去了计算均值 $\mu$ 和减去均值的步骤，只计算均方根 $\text{RMS}(x) = \sqrt{\frac{1}{d_{\text{model}}} \sum_{i=1}^{d_{\text{model}}} x_i^2 + \epsilon}$ 并做缩放，在保持几乎同等收敛效果的同时，**减少了约 10%~15% 的归一化计算开销**，在大模型海量层数和高吞吐推理下收益非常可观。
