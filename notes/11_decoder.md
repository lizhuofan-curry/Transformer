# 11. Transformer Decoder（完整解码器）学习笔记

> **返回导航**：[README.md](../README.md) | **配套代码**：[src/transformer_course/decoder.py](../src/transformer_course/decoder.py) | **上一篇**：[10. Multi-Head Cross-Attention](./10_cross_attention.md) | **下一篇**：[12. Linear + Softmax 输出层](./12_output_layer.md)

---

## 1. 前言与核心动机

在第 08 章中，我们完成了编码器（`TransformerEncoder`），它负责把源语言句子读懂并输出上下文记忆库 `enc_output`。

**Transformer Decoder（完整解码器）** 的核心任务，就是把前面学过的 **Masked Self-Attention（带组合掩码自注意力）**、**Multi-Head Cross-Attention（多头交叉注意力）**、**Position-wise FFN** 与 **Post-Norm 残差连接** 真正串联起来，像乐高积木一样堆叠 `N = 6` 层，端到端地将右移一位的目标序列 `tgt_ids` 转化为可用于预测下一个词的解码隐藏特征。

> [!TIP]
> **一句话对比 Encoder 与 Decoder**
> - **EncoderLayer** 只有 **2 个子层**：多头自注意力 → FFN。
> - **DecoderLayer** 有 **3 个子层**：掩码多头自注意力（回顾已写上文，不偷看未来） → 多头交叉注意力（抬头查阅编码器原文） → FFN（各自独立加工）。

---

## 2. 单层 `DecoderLayer` 与完整 `TransformerDecoder` 结构

[src/transformer_course/decoder.py](../src/transformer_course/decoder.py) 采用与 `encoder.py` 完全一致的 **Post-Norm** 结构，包含三个顶层类：`DecoderLayer`、`PositionalEncoding` 与 `TransformerDecoder`。

### 2.1 单层 `DecoderLayer` 数据流

```text
目标输入 x (B, L_tgt, d_model)
   │
   ├──────────────────────────────────────┐ (残差直连)
   ▼                                      │
子层 1：掩码多头自注意力 (带 tgt_mask)      │
   ▼                                      │
Dropout -> (+) -> LayerNorm (norm1) ◄─────┘
   │
   ├──────────────────────────────────────┐ (残差直连)
   ▼                                      │
子层 2：多头交叉注意力 (Q=x, K/V=enc_out)   │ ◄── 编码器记忆库 enc_output (B, L_src, d_model)
        (仅带 src_mask 屏蔽源 PAD)         │
   ▼                                      │
Dropout -> (+) -> LayerNorm (norm2) ◄─────┘
   │
   ├──────────────────────────────────────┐ (残差直连)
   ▼                                      │
子层 3：Position-wise FFN                  │
   ▼                                      │
Dropout -> (+) -> LayerNorm (norm3) ◄─────┘
   ▼
输出 x (B, L_tgt, d_model)
```

### 2.2 端到端 `TransformerDecoder` 维度流转

以测试代码默认配置 `B = 4`、`L_tgt = 20`、`L_src = 32`、`d_model = 512`、`num_heads = 8`、`num_layers = 6` 为例：

| 步骤 | 核心操作 | 张量形状变化 | 核心说明 |
| :--- | :--- | :--- | :--- |
| **Step 1：自动构造组合掩码** | `causal_mask & padding_mask` | `(4, 20)` → `(4, 1, 20, 20)` | 不传 `tgt_mask` 时自动生成，同时屏蔽未来词和目标 `<PAD>` |
| **Step 2：词嵌入 + 缩放 + 位置编码** | `token_embedding * sqrt(d_model) + PE` | `(4, 20)` → `(4, 20, 512)` | 使用 `padding_idx=0` 保护填充位，量级与位置编码对齐 |
| **Step 3：6 层 `DecoderLayer` 堆叠** | `for layer in self.layers:` | `(4, 20, 512)` → `(4, 20, 512)` | 每层更新 `x`，但 **所有 6 层共用同一份 `enc_output` `(4, 32, 512)`** |
| **Step 4：最终层归一化** | `self.final_norm(x)` | `(4, 20, 512)` | 稳定输出分布，后续送入顶部 `Linear + Softmax` 预测词表 |

* **实测参数量对比**：完整 6 层 `TransformerEncoder` 为 **`34,275,328`**（约 3428 万），而完整 6 层 `TransformerDecoder` 为 **`40,585,216`**（约 4059 万）——多出的约 **631 万** 参数正好来自 6 层里新增的多头交叉注意力（`cross_W_q/k/v/o` 与 `norm2`）。

---

## 3. 关键工程健壮性细节（防踩坑要点）

相比最简教学代码，`decoder.py` 额外加入了 3 项非常实用的工程保护：

### ① 整行全被屏蔽时的 `NaN` 保护
如果某个样本的整行 Key 都被掩码遮住（例如全是 `<PAD>`），直接做 `softmax([-inf, -inf, ...])` 会算出 `NaN`（进而污染整批梯度）。代码通过以下两步彻底规避：

```python
has_visible_key = allowed.any(dim=-1, keepdim=True)
scores = scores.masked_fill(~has_visible_key, 0.0)
attn_weights = F.softmax(scores, dim=-1)
attn_weights = attn_weights.masked_fill(~allowed, 0.0)
```
先将全遮蔽行的分数临时填 `0.0` 保证 `softmax` 数值有限，算完后再把屏蔽位权重清零，确保输出永远满足 `torch.isfinite(output).all() == True`。

### ② 掩码设备与类型自动对齐
通过 `allowed = mask.to(device=scores.device, dtype=torch.bool)`，无论外部传入的是 `0/1` 浮点掩码还是布尔掩码，也不管在 CPU / MPS / CUDA 上运行，都不会触发类型或设备不匹配报错。

### ③ 序列越界检查与奇数维度兼容
- 在 `PositionalEncoding.forward` 中显式校验 `x.size(1) > self.pe.size(1)`，超长时给出清晰报错提示；
- 填充余弦列时截取 `div_term[:pe[:, 1::2].size(1)]`，兼容奇数 `d_model`；
- 保持所有类都在模块顶层定义，通过 `torch.save(TransformerDecoder(), ...)` 完整序列化验证。

---

## 4. 总结与延伸思考

* **本节核心**：`TransformerDecoder` 完成了从目标 Token ID 到上下文解码特征的完整闭环，它与 `TransformerEncoder` 共同构成了原始 Transformer 的两大半壁江山。
* **下一步（完整 Transformer）**：只需要把 `TransformerEncoder`、`TransformerDecoder` 以及顶部的 `Linear(d_model, vocab_size)`（支持与 Embedding 做 **Weight Tying 权重共享**）组装到一起，再写上训练循环与自回归生成函数，你就从零亲手造出一台完整的 Transformer 模型了！
