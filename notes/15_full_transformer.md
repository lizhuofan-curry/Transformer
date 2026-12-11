# 15. 完整 Transformer Encoder-Decoder 模型总装与参数精算学习笔记

> **返回导航**：[README.md](../README.md) | **配套代码**：[src/transformer_course/transformer.py](../src/transformer_course/transformer.py) | **上一篇**：[14. Transformer 训练工程体系](./14_training_engineering.md)

---

## 1. 前言：把三大核心模块总装成整机

历经前 14 章的逐层拆解，我们已经亲手掌握了 Transformer 的每一块积木。站在收官之章回望，一台完整的原始 **Encoder-Decoder Transformer** 其实只需要把三大顶层部件严丝合缝地扣在一起：

1. **`TransformerEncoder`**（已实现于 [src/transformer_course/encoder.py](../src/transformer_course/encoder.py)）：接收源序列 `src`，一次性并行编码出上下文记忆库 `enc_output`；
2. **`TransformerDecoder`**（已实现于 [src/transformer_course/decoder.py](../src/transformer_course/decoder.py)）：接收右移目标序列 `tgt` 与 `enc_output`，通过 6 层三子层结构提取解码隐藏状态；
3. **`TransformerOutputLayer`**（详见 [12. Linear + Softmax 输出层](./12_output_layer.md)）：将 `d_model` 维解码隐藏状态投影为词表维度的 `logits`，并与 Embedding 层开启 **Weight Tying（权重绑定）**。

---

## 2. 完整 `Transformer` 架构设计与核心接口拆解

### 2.1 为什么要把方法拆成 `encode`、`decode` 和 `forward` 三个接口？

在设计顶层 `Transformer` 类时，标准工程实践不会把所有逻辑都塞进一个 `forward` 里，而是显式拆分为三个方法：

```python
class Transformer(nn.Module):
    def __init__(self, src_vocab, tgt_vocab, d_model=512, num_heads=8,
                 num_layers=6, d_ff=2048, max_len=5000, dropout=0.1, pad_token_id=0):
        super().__init__()
        self.pad_token_id = pad_token_id
        self.encoder = TransformerEncoder(
            vocab_size=src_vocab, d_model=d_model, num_heads=num_heads,
            d_ff=d_ff, num_layers=num_layers, max_len=max_len,
            dropout=dropout, pad_token_id=pad_token_id
        )
        self.decoder = TransformerDecoder(
            vocab_size=tgt_vocab, d_model=d_model, num_heads=num_heads,
            d_ff=d_ff, num_layers=num_layers, max_len=max_len,
            dropout=dropout, pad_token_id=pad_token_id
        )
        self.output_layer = TransformerOutputLayer(
            d_model=d_model, vocab_size=tgt_vocab,
            shared_embedding_weight=self.decoder.token_embedding.weight
        )
        self._init_parameters()

    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        # 重置 padding_idx 行为全 0（防 Xavier 覆盖）
        with torch.no_grad():
            self.encoder.token_embedding.weight[self.pad_token_id].zero_()
            self.decoder.token_embedding.weight[self.pad_token_id].zero_()

    def make_src_mask(self, src):
        return (src != self.pad_token_id).unsqueeze(1).unsqueeze(2)

    def encode(self, src):
        return self.encoder(src)

    def decode(self, tgt, enc_output, tgt_mask=None, src_mask=None):
        dec_output = self.decoder(tgt, enc_output, tgt_mask=tgt_mask, src_mask=src_mask)
        return self.output_layer(dec_output)

    def forward(self, src, tgt, src_mask=None, tgt_mask=None):
        if src_mask is None:
            src_mask = self.make_src_mask(src)
        enc_output = self.encode(src)
        return self.decode(tgt, enc_output, tgt_mask=tgt_mask, src_mask=src_mask)
```

- **训练阶段**：直接调一次 `logits = model(src, tgt_input)`，整句话一步到位并行算完；
- **自回归推理阶段**：源句子在整个翻译过程中固定不变！拆出独立的 `enc_output = model.encode(src)` 后，**Encoder 在循环外只需跑 1 次**，随后的 `for` 循环里只反复调用 `model.decode(tgt, enc_output, src_mask=src_mask)` 即可，省去 `T-1` 次重复编码开销！

---

## 3. 亲手编写 `transformer.py` 时的 3 个关键防坑提醒

在后续将你自己的完整模型代码对接到现有 [encoder.py](../src/transformer_course/encoder.py) 与 [decoder.py](../src/transformer_course/decoder.py) 时，特别留意以下 3 处极易踩坑的细节：

### ① 记得把 `src_mask` 传给 `Decoder` 的交叉注意力
- `encoder.py` 内部会自动根据 `pad_token_id` 生成掩码屏蔽自身的 `<PAD>`；
- 但在 `Transformer.forward`（以及推理循环 `decode`）中，**一定要构造 `src_mask = (src != pad_token_id).unsqueeze(1).unsqueeze(2)` 并传给 `decoder(..., src_mask=src_mask)`**，否则 Decoder 第 2 子层 Cross-Attention 在查阅 `enc_output` 时会把源句子末尾的 `<PAD>` 也纳进来分配注意力权重！

### ② 参数顺序与属性名对齐
- 本仓库 [encoder.py](../src/transformer_course/encoder.py) 与 [decoder.py](../src/transformer_course/decoder.py) 的构造函数首参均为 `vocab_size`（推荐统一用**关键字参数**传参，彻底杜绝位置传参错位）；
- `TransformerDecoder` 内部的词嵌入属性名为 `self.decoder.token_embedding.weight`，做 Weight Tying 时直接将其赋给 `self.output_layer.projection.weight` 即可。

### ③ `Xavier` 均匀初始化与 `padding_idx` 零向量保护
- **为什么要做 `nn.init.xavier_uniform_(p)`？**
  Xavier 初始化根据每层输入与输出维度（$\pm\sqrt{\frac{6}{d_{\text{in}} + d_{\text{out}}}}$）校准初始权重尺度，使前向激活值与反向梯度在穿过 6 层编码器 + 6 层解码器时方差不爆炸也不消失，对 Post-Norm Transformer 收敛至关重要。
- **隐藏陷阱**：遍历 `for p in self.parameters(): if p.dim() > 1:` 时，`nn.Embedding` 的二维权重表 `(V, d_model)` 也会被 `xavier_uniform_` 刷成非零随机数，把原本专门设为全 `0` 的 `padding_idx` 行覆盖掉！因此在初始化末尾加两行 `weight[pad_id].zero_()` 是非常地道严谨的工程习惯。

---

## 4. 端到端数据流与张量维度全链路追踪

以中译英批次 `batch_size = 2`、源序列长度 `src_len = 10`、右移目标序列长度 `tgt_len = 8`、`d_model = 512`、`num_heads = 8`、`d_ff = 2048`、`vocab_size = 32000` 为例，从输入整数 ID 到最终词表概率的完整流转如下：

```text
======================== 【第一棒：Encoder 编码阶段】 ========================
src Token IDs               : (2, 10)
  ├── 生成源掩码 src_mask    : (2, 1, 1, 10)          ← 屏蔽原文末尾 <PAD>
  ▼
Token Embedding * √512 + PE : (2, 10, 512)
  ▼
6 × EncoderLayer            : (2, 10, 512)
  ├── 多头自注意力分数矩阵    : (2, 8, 10, 10)         ← 源句内部双向对齐 (10×10 正方形)
  └── FFN 升维再降维         : (2, 10, 2048) -> (2, 10, 512)
  ▼
final_norm -> enc_output    : (2, 10, 512)           ← 原文记忆库（推理时全程固定复用！）

======================== 【第二棒：Decoder 解码阶段】 ========================
tgt Token IDs (右移带 <BOS>) : (2, 8)
  ├── 自动生成组合 tgt_mask  : (2, 1, 8, 8)           ← 下三角因果掩码 & 目标 Padding 掩码
  ▼
Output Embedding * √512 + PE: (2, 8, 512)
  ▼
6 × DecoderLayer            : (2, 8, 512)
  ├── 子层1 Masked Self-Attn : 分数 (2, 8, 8, 8)      ← 只看已生成目标上文 (8×8 下三角)
  ├── 子层2 Cross-Attention  : 分数 (2, 8, 8, 10)     ← 8 个目标 Q 查 10 个原文 K (8×10 长方形!)
  └── 子层3 Position-wise FFN: (2, 8, 2048) -> (2, 8, 512)
  ▼
final_norm -> dec_output    : (2, 8, 512)

======================== 【第三棒：词表投影与输出阶段】 ======================
Linear (512 -> 32000, 共享权重): (2, 8, 32000)        ← 原始未归一化打分 Logits
  ├── 训练路径 ──► 直接喂入 CrossEntropyLoss(ignore_index=0, label_smoothing=0.1)
  └── 推理路径 ──► 取最后一步 logits[:, -1, :] (2, 32000) -> Softmax -> 解码策略吐出新词
```

---

## 5. Transformer Base 参数量逐项精确手算账本

经常在论文里看到“Transformer Base 大约有 **60M～65M** 参数”，这几千万参数究竟花在了哪里？我们以标准配置 $d_{\text{model}} = 512, h = 8, d_{ff} = 2048, N = 6, V = 32000$ 逐项算清每一笔账（忽略占比不足 `0.1%` 的一维偏置与 LayerNorm $\gamma, \beta$ 时的主干公式 vs 含偏置精确值）：

### 5.1 单层核心积木参数公式
1. **一个多头注意力子层（`W_q, W_k, W_v, W_o` 四个 `512 × 512` 矩阵）**：

   $$4 \times d_{\text{model}}^2 = 4 \times 512^2 = 1,048,576 \approx \mathbf{1.05\text{M}}$$

   （含偏置精确值：$4 \times (512 \times 512 + 512) = 1,050,624$）

2. **一个 FFN 前馈子层（升维 `512 × 2048` + 降维 `2048 × 512`）**：

   $$2 \times d_{\text{model}} \times d_{ff} = 2 \times 512 \times 2048 = 2,097,152 \approx \mathbf{2.10\text{M}}$$

   （含偏置精确值：$512 \times 2048 + 2048 + 2048 \times 512 + 512 = 2,099,712$）

> [!TIP]
> **黄金比例直觉**：在标准 Transformer 的每一层里，**FFN 的参数量（`2.10M`）恰好是一个多头注意力子层（`1.05M`）的整整 2 倍**！

### 5.2 整机总参数量汇总表（$V = 32000$）

| 核心模块 | 参数计算拆解 | 不含偏置主干近似 | PyTorch `numel()` 精确值 |
| :--- | :--- | :---: | :---: |
| **词表 Embedding 层** | $V \times d_{\text{model}} = 32000 \times 512$ | `16.38M` | `16,384,000` |
| **Encoder 主干（6 层）** | $6 \times (\text{1 个自注意力} + \text{1 个 FFN}) = 6 \times 3.15\text{M}$ | `18.87M` | `18,915,328` |
| **Decoder 主干（6 层）** | $6 \times (\text{2 个注意力} + \text{1 个 FFN}) = 6 \times 4.19\text{M}$ | `25.17M` | `25,225,216` |
| **Output Linear 投影层** | 与 Decoder Embedding **Weight Tying 共享** | **`0`（立省 `16.38M`）** | **`0`** |
| **整机总计（源/目标/输出 三重共享）** | $1 \times \text{Emb} + \text{Enc}_6 + \text{Dec}_6$ | **`≈ 60.4M`**（若 $V=37000$ 即原论文 **`≈ 65M`**） | **`60,524,544`** |
| **整机总计（源/目标词表独立，仅解码端双重绑定）** | $2 \times \text{Emb} + \text{Enc}_6 + \text{Dec}_6$ | **`≈ 76.8M`** | **`76,908,544`** |

*(注：若按本仓库 `encoder.py` / `decoder.py` 默认测试词表 $V = 30000$ 代入，单张词表为 `15,360,000`，对应 `TransformerEncoder` 总参数量恰好为第 08 章实测的 `34,275,328`，`TransformerDecoder` 总参数量恰好为第 11 章实测的 `40,585,216`——前后每一笔数字都能分毫不差地对上账！)*

---

## 6. 全篇收官总结：从原始 Transformer 走向现代大模型宇宙

恭喜你一路通关到这里！现在回看任何主流大语言模型（如 LLaMA 3、Qwen2.5、DeepSeek）的源码，你会发现它们不过是在我们亲手拆解的这套底座上做了几处模块化升级：

| 原始 Transformer (2017) 组件 | 现代主流 LLM (LLaMA / Qwen / DeepSeek) 演进形态 | 对应本仓库章节 |
| :--- | :--- | :--- |
| **Encoder-Decoder** 双塔架构 | 精简为纯 **Decoder-only** 自回归统一架构 | [00](./00_overview.md)、[09](./09_causal_mask.md) |
| **Sinusoidal** 正弦余弦绝对位置编码 | **RoPE** 旋转相对位置编码 | [02](./02_positional_encoding.md) |
| 标准手写点积注意力 | **FlashAttention** IO 感知分块硬件加速 | [03](./03_self_attention.md) |
| 标准多头注意力 **MHA** | **GQA** 分组查询注意力 / **MLA** 多头潜在注意力（大幅压缩 KV Cache） | [04](./04_multi_head_attention.md)、[13](./13_decoding_and_inference.md) |
| **Post-Norm + LayerNorm** | **Pre-Norm + RMSNorm**（主干无阻挡，训练更稳更快） | [06](./06_add_norm.md) |
| **ReLU / GELU** 两层 FFN | **SwiGLU** 门控双通道 FFN（或 **MoE** 混合专家稀疏 FFN） | [07](./07_ffn.md) |
| Greedy / Beam Search | **Temperature + Top-p (Nucleus) 核采样** + **KV Cache** | [13](./13_decoding_and_inference.md) |
| Noam LR + FP32 训练 | **AdamW + Warmup & Cosine Decay + BF16/FP8 混合精度** | [14](./14_training_engineering.md) |

底层原理一旦扎稳根基，后续无论是进入 **大模型预训练（Pre-training）** 还是 **后训练对齐（SFT / DPO / RL）**，你都能一眼看穿表象直抵本质！
