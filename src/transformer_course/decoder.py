import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DecoderLayer(nn.Module):
    '''
    单个 Transformer Decoder Layer (Post-Norm 结构, 原始论文)
    完整包含：
        子层1:掩码多头自注意力 (Masked Self-Attention) + Dropout + 残差连接 + 层归一化
        子层2:多头交叉注意力 (Cross-Attention) + Dropout + 残差连接 + 层归一化
        子层3:前馈神经网络 (Position-wise FFN) + Dropout + 残差连接 + 层归一化
    无外部组件依赖，可直接实例化使用
    '''
    def __init__(
            self,
            d_model: int = 512,      # 模型维度，与词嵌入、位置编码维度一致 (论文默认 512)
            num_heads: int = 8,      # 注意力头数 (论文默认 8)
            d_ff: int = 2048,        # FFN隐藏层维度 (论文默认 2048，即 d_model 的 4 倍)
            dropout: float = 0.1     # Dropout概率 (论文默认 0.1)
    ):
        super().__init__()
        self.dropout_p = dropout

        # 维度校验：d_model 必须能被 num_heads 整除，才能均匀拆分每个头的维度
        assert d_model % num_heads == 0  # d_model 必须能被 num_heads 整除，否则无法拆分多头
        self.num_heads = num_heads       # 注意力头数
        self.d_k = d_model // num_heads  # 每个注意力头的维度 (512 / 8 = 64)

        # -------------------- 组件1: 掩码多头自注意力 (Masked Self-Attention) --------------------
        # 目标序列内部做自注意力，需要配合「因果掩码 + 目标 Padding 掩码」防止偷看未来词
        # 多头注意力的线性投影矩阵 (Q, K, V 各一个，一次投影后拆分多头，提升效率)
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        # 多头自注意力的输出投影矩阵 (将 h 个头的输出拼接后，映射回 d_model 维度)
        self.W_o = nn.Linear(d_model, d_model)
        # 掩码自注意力输出后的 Dropout (子层输出后)
        self.dropout_self = nn.Dropout(dropout)

        # -------------------- 组件2: 多头交叉注意力 (Multi-Head Cross-Attention) --------------------
        # 连接 Encoder 和 Decoder 的桥梁：Q 来自 Decoder 隐藏状态，K/V 来自 Encoder 输出
        # 只需要使用源序列 Padding Mask (不需要因果掩码)
        self.cross_W_q = nn.Linear(d_model, d_model)
        self.cross_W_k = nn.Linear(d_model, d_model)
        self.cross_W_v = nn.Linear(d_model, d_model)
        # 交叉注意力的输出投影矩阵
        self.cross_W_o = nn.Linear(d_model, d_model)
        # 交叉注意力输出后的 Dropout (子层输出后)
        self.dropout_cross = nn.Dropout(dropout)

        # -------------------- 组件3: 前馈神经网络 (Position-wise FFN) --------------------
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff),  # 升维: d_model -> d_ff (512 -> 2048)
            nn.GELU(),                 # 激活函数 (现代常用，无死亡 ReLU 问题)
            nn.Dropout(dropout),       # FFN 中间层 Dropout (增强正则化)
            nn.Linear(d_ff, d_model),  # 降维: d_ff -> d_model (2048 -> 512)
        )
        # FFN 输出后的 Dropout (子层输出后)
        self.dropout_ffn = nn.Dropout(dropout)

        # -------------------- 组件4: 层归一化 (Post-Norm 结构，三个子层各一个) --------------------
        self.norm1 = nn.LayerNorm(d_model)  # 掩码多头自注意力子层的归一化
        self.norm2 = nn.LayerNorm(d_model)  # 多头交叉注意力子层的归一化
        self.norm3 = nn.LayerNorm(d_model)  # FFN 子层的归一化

    def scaled_dot_product_attention(self, query, key, value, mask=None):
        '''计算缩放点积注意力 (Scaled Dot-Product Attention)，自注意力与交叉注意力共用'''
        d_k = query.size(-1)
        # 1. 计算注意力分数: (B, h, L_q, d_k) * (B, h, d_k, L_k) -> (B, h, L_q, L_k)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)

        # 2. 应用掩码 (True/1 表示可见，False/0 表示遮蔽)
        if mask is not None:
            allowed = mask.to(device=scores.device, dtype=torch.bool)
            scores = scores.masked_fill(~allowed, float('-inf'))

            # 边界保护：如果整行都被遮住 (例如全是 PAD)，避免 softmax(-inf, ...) 产生 NaN
            has_visible_key = allowed.any(dim=-1, keepdim=True)
            scores = scores.masked_fill(~has_visible_key, 0.0)

        # 3. Softmax 归一化，得到注意力权重
        attn_weights = F.softmax(scores, dim=-1)
        if mask is not None:
            # 将被屏蔽位置的权重显式清零，保证完全屏蔽
            attn_weights = attn_weights.masked_fill(~allowed, 0.0)

        # 4. 注意力权重 Dropout (增强正则化，eval() 模式下自动关闭)
        attn_weights = F.dropout(attn_weights, p=self.dropout_p, training=self.training)

        # 5. 加权求和，得到每个头的输出: (B, h, L_q, L_k) * (B, h, L_k, d_k) -> (B, h, L_q, d_k)
        output = torch.matmul(attn_weights, value)
        return output, attn_weights

    def forward(
            self,
            x: torch.Tensor,
            enc_output: torch.Tensor,
            tgt_mask: torch.Tensor = None,
            src_mask: torch.Tensor = None
    ) -> torch.Tensor:
        '''
        单个 Decoder Layer 前向传播 (Post-Norm 结构)
        Args:
            x: 目标序列输入特征, 维度 (B, L_tgt, d_model)
            enc_output: 编码器最终输出 (记忆库), 维度 (B, L_src, d_model)
            tgt_mask: 目标序列组合掩码 (因果掩码 & 目标 Padding 掩码), 维度 (B, 1, L_tgt, L_tgt)
            src_mask: 源序列 Padding 掩码, 维度 (B, 1, 1, L_src)
        Returns:
            x: 输出特征, 维度 (B, L_tgt, d_model) -> 与输入维度一致，支持残差连接和层堆叠
        '''
        B, L_tgt, D = x.shape
        L_src = enc_output.size(1)

        # ------------------- 子层1: 掩码多头自注意力 + Dropout + 残差连接 + 层归一化 -------------------
        # 1. 线性投影：Q, K, V 均来自解码器输入 x (维度均为 (B, L_tgt, d_model))
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # 2. 拆分多头: (B, L_tgt, d_model) -> (B, L_tgt, num_heads, d_k) -> (B, num_heads, L_tgt, d_k)
        # 目的：实现 h 个注意力头的并行计算，提升效率
        Q = Q.view(B, L_tgt, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(B, L_tgt, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(B, L_tgt, self.num_heads, self.d_k).transpose(1, 2)

        # 3. 计算掩码自注意力 (传入 tgt_mask，防止偷看未来词并屏蔽目标 PAD)
        self_attn_output, _ = self.scaled_dot_product_attention(Q, K, V, tgt_mask)

        # 4. 拼接多头: (B, num_heads, L_tgt, d_k) -> (B, L_tgt, num_heads, d_k) -> (B, L_tgt, d_model)
        self_attn_output = self_attn_output.transpose(1, 2).contiguous().view(B, L_tgt, D)

        # 5. 输出投影：将拼接后的多头输出映射回 d_model 维度
        self_attn_output = self.W_o(self_attn_output)

        # 6. Dropout (子层输出) + 残差连接：输入 x + 掩码自注意力输出
        x = x + self.dropout_self(self_attn_output)

        # 7. 层归一化：对残差连接结果归一化，稳定特征分布
        x = self.norm1(x)

        # ------------------- 子层2: 多头交叉注意力 + Dropout + 残差连接 + 层归一化 -------------------
        # 1. 线性投影：Q 来自上一子层的输出 x，K 和 V 来自编码器输出 enc_output
        Q = self.cross_W_q(x)
        K = self.cross_W_k(enc_output)
        V = self.cross_W_v(enc_output)

        # 2. 拆分多头：注意 Q 长度是 L_tgt，K/V 长度是 L_src (两者可以不同)
        Q = Q.view(B, L_tgt, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(B, L_src, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(B, L_src, self.num_heads, self.d_k).transpose(1, 2)

        # 3. 计算交叉注意力 (只需传入 src_mask 屏蔽源序列 PAD，不加因果掩码)
        cross_attn_output, _ = self.scaled_dot_product_attention(Q, K, V, src_mask)

        # 4. 拼接多头：输出长度永远跟随 Q，恢复为 (B, L_tgt, d_model)
        cross_attn_output = cross_attn_output.transpose(1, 2).contiguous().view(B, L_tgt, D)

        # 5. 输出投影
        cross_attn_output = self.cross_W_o(cross_attn_output)

        # 6. Dropout (子层输出) + 残差连接
        x = x + self.dropout_cross(cross_attn_output)

        # 7. 层归一化
        x = self.norm2(x)

        # ---------------------- 子层3: FFN + Dropout + 残差连接 + 层归一化 -------------------------
        # 1. FFN 前向传播：对每个目标 Token 独立进行非线性变换
        ffn_output = self.ffn(x)

        # 2. Dropout (子层输出) + 残差连接：上一步输出 + FFN 输出
        x = x + self.dropout_ffn(ffn_output)

        # 3. 层归一化：对残差连接结果归一化，稳定训练过程
        x = self.norm3(x)

        return x


class PositionalEncoding(nn.Module):
    '''正弦余弦位置编码 (与 Encoder 中计算方式完全一致)'''
    def __init__(self, d_model: int, max_len: int, dropout: float):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)  # 位置编码后的 Dropout (输入层位置)
        self.d_model = d_model

        # 预先生成所有位置的编码：(max_len, d_model)
        pe = torch.zeros(max_len, d_model)
        # 生成位置向量 (max_len, 1)，方便广播
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        # 生成频率项: (d_model/2,)，避免直接计算大数幂，提升数值稳定性
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        # 填充 PE 矩阵：偶数维度用 sin，奇数维度用 cos (兼容奇数 d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[:pe[:, 1::2].size(1)])

        # 增加批次维度: (1, max_len, d_model)，方便与 embedding 广播相加
        pe = pe.unsqueeze(0)

        # 注册为 buffer，不参与梯度更新，随模型保存/加载
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(1) > self.pe.size(1):
            raise ValueError(f'目标序列长度 {x.size(1)} 超过 max_len ({self.pe.size(1)})，请增大 max_len')
        # 融合位置编码：x (Embedding) + pe (位置编码)，只取前 L 个位置
        x = x + self.pe[:, :x.size(1), :]
        # 位置编码后的 Dropout (输入层位置)
        return self.dropout(x)


class TransformerDecoder(nn.Module):
    '''
    完整 Transformer Decoder (端到端处理)
    包含：输入层 (Token Embedding + Positional Encoding) + N 个 Decoder Layer 堆叠 + 最终层归一化
    无外部组件依赖，可直接实例化、训练和推理 (词表线性输出层放在完整 Transformer 顶部)
    '''
    def __init__(
            self,
            vocab_size: int = 30000,  # 目标语言词表大小 (默认 30000)
            d_model: int = 512,       # 模型维度 (与 Decoder Layer 一致，论文默认 512)
            num_heads: int = 8,       # 注意力头数 (与 Decoder Layer 一致)
            d_ff: int = 2048,         # FFN 隐藏层维度 (与 Decoder Layer 一致)
            num_layers: int = 6,      # Decoder Layer 堆叠层数 (论文默认 6 层)
            max_len: int = 5000,      # 最大序列长度 (用于预先生成位置编码，默认 5000)
            dropout: float = 0.1,     # Dropout 概率 (全局统一)
            pad_token_id: int = 0     # Padding Token 的 ID (默认 0)
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        self.num_layers = num_layers

        # -------------- 输入层1: Token Embedding (目标词元嵌入) ---------------------
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,   # 目标词表大小
            embedding_dim=d_model,       # 嵌入维度 (与 d_model 一致)
            padding_idx=pad_token_id     # 指定 padding Token 的 ID，避免更新其嵌入权重
        )

        # --------------- 输入层2: Positional Encoding (位置编码) --------------------
        self.positional_encoding = PositionalEncoding(d_model, max_len, dropout)

        # -------------------- 核心层：堆叠 N 个 Decoder Layer --------------------
        # 使用 nn.ModuleList 管理，每层拥有独立可学习参数
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)  # 调用前面实现的单个 Decoder Layer
            for _ in range(num_layers)
        ])

        # -------------------- 输出层：最终层归一化 (稳定输出特征分布) ------------------
        self.final_norm = nn.LayerNorm(d_model)

    def forward(
            self,
            input_ids: torch.Tensor,
            enc_output: torch.Tensor,
            tgt_mask: torch.Tensor = None,
            src_mask: torch.Tensor = None
    ) -> torch.Tensor:
        '''
        完整 Decoder 前向传播 (端到端)
        Args:
            input_ids: 右移一位后、开头带 <BOS> 的目标 Token ID 序列, 维度 (B, L_tgt)
            enc_output: 编码器最终输出 (所有解码层共用同一份), 维度 (B, L_src, d_model)
            tgt_mask: 可选目标组合掩码, 维度 (B, 1, L_tgt, L_tgt)，不传时自动生成
            src_mask: 可选源序列 Padding 掩码, 维度 (B, 1, 1, L_src)
        Returns:
            output: 解码器隐藏特征, 维度 (B, L_tgt, d_model) -> 后续送入 Linear + Softmax 预测词表
        '''
        # --------------------- 步骤1: 自动生成目标组合掩码 (因果掩码 & 目标 Padding 掩码) -------------------
        if tgt_mask is None:
            L_tgt = input_ids.size(1)
            # 1. 下三角因果掩码: (L_tgt, L_tgt) -> 显式扩展为 (1, 1, L_tgt, L_tgt)
            causal_mask = torch.tril(
                torch.ones(L_tgt, L_tgt, dtype=torch.bool, device=input_ids.device)
            ).unsqueeze(0).unsqueeze(0)
            # 2. 目标 Padding 掩码: (B, L_tgt) -> (B, 1, 1, L_tgt)，屏蔽作为 Key 的 PAD
            padding_mask = (input_ids != self.pad_token_id).unsqueeze(1).unsqueeze(2)
            # 3. 逻辑与组合: 广播得到 (B, 1, L_tgt, L_tgt)
            tgt_mask = causal_mask & padding_mask

        # --------------------- 步骤2: Token Embedding + 缩放 + 位置编码 -----------------
        # 1. Token Embedding: (B, L_tgt) -> (B, L_tgt, d_model)
        x = self.token_embedding(input_ids)
        # 2. 缩放：乘以 sqrt(d_model)，使 embedding 与位置编码量级匹配
        x = x * math.sqrt(self.d_model)
        # 3. 融合位置编码: (B, L_tgt, d_model) + (1, L_tgt, d_model) 广播相加，并应用 Dropout
        x = self.positional_encoding(x)

        # ---------------------- 步骤3: 逐层通过 N 个 Decoder Layer ------------------------
        # 每层更新 x，同时传入同一份编码器输出 enc_output 以及两个掩码
        for layer in self.layers:
            x = layer(x, enc_output, tgt_mask=tgt_mask, src_mask=src_mask)

        # ---------------------- 步骤4: 最终层归一化，输出解码隐藏特征 ---------------------
        x = self.final_norm(x)
        return x


# 测试代码 (验证完整 TransformerDecoder 功能)
if __name__ == '__main__':
    # 1. 初始化完整 TransformerDecoder (使用论文默认参数)
    decoder = TransformerDecoder(
        vocab_size=30000,
        d_model=512,
        num_heads=8,
        d_ff=2048,
        num_layers=6,  # 论文默认 6 层
        max_len=5000,
        dropout=0.1,
        pad_token_id=0
    )

    # 2. 模拟目标序列输入：右移一位、带 <BOS> 的 Token ID 序列 (B=4, L_tgt=20)
    tgt_ids = torch.randint(1, 30000, (4, 20))  # Token ID 范围: 1~29999 (排除 pad_token_id = 0)
    tgt_ids[0, 15:] = 0  # 第一个样本：后 5 个位置为 padding
    tgt_ids[1, 18:] = 0  # 第二个样本：后 2 个位置为 padding
    tgt_ids[2, 12:] = 0  # 第三个样本：后 8 个位置为 padding

    # 3. 模拟源序列 Padding Mask 与 Encoder 输出 (B=4, L_src=32, d_model=512)
    src_ids = torch.randint(1, 30000, (4, 32))
    src_ids[0, 25:] = 0
    src_ids[1, 28:] = 0
    src_mask = (src_ids != 0).unsqueeze(1).unsqueeze(2)  # 形状: (4, 1, 1, 32)
    enc_output = torch.randn(4, 32, 512)

    # 4. 前向传播，端到端处理 (tgt_mask 不传时自动生成组合掩码)
    output = decoder(tgt_ids, enc_output, src_mask=src_mask)

    # 5. 打印结果，验证维度、数值稳定性与参数量
    print(f'完整 Decoder 输入形状 (目标 Token ID): {tgt_ids.shape}')        # 预期 [4, 20]
    print(f'模拟 Encoder 输出形状 (源序列记忆库): {enc_output.shape}')     # 预期 [4, 32, 512]
    print(f'完整 Decoder 输出形状 (解码隐藏特征): {output.shape}')          # 预期 [4, 20, 512]
    print(f'输出是否全部有限 (无 NaN/Inf): {torch.isfinite(output).all().item()}')

    total_params = sum(p.numel() for p in decoder.parameters())
    print(f'完整 Decoder 总参数量：{total_params}')
