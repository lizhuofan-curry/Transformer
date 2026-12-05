import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class EncoderLayer(nn.Module):
    '''
    单个 Transformer Encoder Layer (Post-Norm 结构,原始论文)
    完整包含：多头注意力 + Dropout + 残差连接 + 层归一化 + FFN + Dropout + 残差连接 + 层归一化
    无外部组件依赖，可直接示例化使用 (对应 8.1 核心,整合之前所有核心组件)
    '''
    def __init__(
            self,
            d_model:int = 512,      # 模型维度，与词嵌入，位置编码维度一致(论文默认一致)
            num_heads:int =8,       # 注意力头数 (论文默认 8)
            d_ff: int = 2048,       # FFN隐藏层维度(论文默认2048，即d_model的4倍)
            dropout:float = 0.1     # Dropout概率(论文默认0.1)
    ):
        super().__init__()
        self.dropout_p = dropout

        # ------------------------------ 组件1:多头注意力(Self-Attention)-----------------------
        # 定义多头注意力 (整合单个注意力头，实现并行计算)
        self.num_heads = num_heads
        self.d_k = d_model // num_heads # 每个注意力头的维度(必须能整除d_model)
        assert d_model % num_heads == 0 # d_model 必须能被 num_heads 整除，否则无法拆分多头

        # 多头注意力的线性投影矩阵(Q,K,V各一个，一次投影后拆分多头，提升效率)
        self.W_q = nn.Linear(d_model,d_model)
        self.W_k = nn.Linear(d_model,d_model)
        self.W_v = nn.Linear(d_model,d_model)

        # 多头注意力的输出投影矩阵 (将h个头的输出拼接后，映射回d_model维度)
        self.W_o = nn.Linear(d_model,d_model)
        # 多头注意力输出后的Dropout(子层输出后)
        self.dropout_attn = nn.Dropout(dropout)

        # -------------------- 组件2: 前馈神经网络 (Position-wise FFN) --------------------
        self.ffn = nn.Sequential(
            nn.Linear(d_model,d_ff), # 升维: d_model -> d_ff (512->2048)
            nn.GELU(),               # 激活函数 (现代常用，无死亡ReLU问题)
            nn.Dropout(dropout),     # FFN中间层Dropout(增强正则化)
            nn.Linear(d_ff,d_model), # 降维: d_ff -> d_model (2048->512)
        )

        # FFN输出后的Dropout (子层输出后)
        self.dropout_ffn = nn.Dropout(dropout)

        # --------------------- 组件3: 层归一化 (Post-Norm结构，两个子层各一个)-----------------
        self.norm1 = nn.LayerNorm(d_model)  # 多头自注意力子层的归一化
        self.norm2 = nn.LayerNorm(d_model)  # FFN子层的归一化

    def scale_dot_product_attention(self, query, key, value, mask=None):
        '''计算缩放点积注意力 (Scaled Dot-Product Attention)'''
        d_k = query.size(-1)
        # 1. 计算注意力分数: (B, h, L_q, d_k) * (B, h, d_k, L_k) -> (B, h, L_q, L_k)
        scores = torch.matmul(query, key.transpose(-2, -1)) / math.sqrt(d_k)
        # 2. 应用 Padding Mask，屏蔽无效位置
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))
        # 3. Softmax 归一化，得到注意力权重
        attn_weights = F.softmax(scores, dim=-1)
        # 4. 注意力权重 Dropout（增强正则化）
        attn_weights = F.dropout(attn_weights, p=self.dropout_p, training=self.training)
        # 5. 加权求和，得到输出
        output = torch.matmul(attn_weights, value)
        return output, attn_weights

    def forward(self,x:torch.Tensor,mask:torch.Tensor = None) -> torch.Tensor:
        '''
        单个 Encoder Layer 前向传播 (Post-Norm 结构)
        Args:
            x:输出特征,维度 (B,L,d_model) -> 与所有组件输入输出维度一致
            mask: Padding Mask,维度 (B,1,1,L) -> 适配多头注意力的维度广播
        Returns:
            x:输出特征,维度(B,L,d_model) -> 与输入维度一致，支持残差连接和层堆叠 
        '''
        # ------------------- 子层1:多头自注意力 + Dropout + 残差连接 + 层归一化 ----------------
        # 1.线性投影，将输入x分别投影为Q,K,V(维度均为(B,L,d_model))
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # 2.拆分多头:(B,L,d_model) -> (B,L,num_heads,d_k) -> (B,num_heads,L,d_k)
        # 目的：实现h个注意力头的并行计算，提升效率
        Q = Q.view(Q.size(0),Q.size(1),self.num_heads,self.d_k).transpose(1,2)
        K = K.view(K.size(0),K.size(1),self.num_heads,self.d_k).transpose(1,2)
        V = V.view(V.size(0),V.size(1),self.num_heads,self.d_k).transpose(1,2)

        # 3.计算多头自注意力(调用内部定义的scaled_dot_product_attention)
        attn_output,_ = self.scale_dot_product_attention(Q,K,V,mask)

        # 4.拼接多头(B,num_heads,L,d_k) -> (B,L,num_heads,d_k) -> (B,L,d_model)
        # 目的：将多个注意力头的输出整合，恢复为d_model
        attn_output = attn_output.transpose(1,2).contiguous().view(attn_output.size(0),-1,self.num_heads*self.d_k)

        # 5.输出投影:将拼接后的多头输出，映射回d_model维度
        attn_output = self.W_o(attn_output)

        # 6.Dropout(子层输出) + 残差连接：输入x + 自注意力输出(保留原始输入信息)
        x = x + self.dropout_attn(attn_output)

        # 7.层归一化:对残差连接的结果进行归一化，稳定特征分布
        x = self.norm1(x)

        # ---------------------- 子层2:FFN+Dropout+残差连接+层归一化 -------------------------
        # 1. FFN前向传播:对每个Token独立进行非线性变换
        ffn_output = self.ffn(x)

        # 2.Dropout(子层输出) + 残差连接:上一步输出 + FFN输出
        x = x + self.dropout_ffn(ffn_output)

        # 3. 层归一化:对残差连接结果进行归一化，稳定训练过程
        x = self.norm2(x)

        return x


class TransformerEncoder(nn.Module):
    '''
    完整 Transformer Encoder (端到端处理)
    包含:输入层:(Token Embedding + Positional Encoding) + N个Encoder Layer 堆叠 + 最终层归一化
    无外部组件依赖,可直接示例化,训练和推理
    '''
    def __init__(
            self,
            vocab_size:int = 30000, # 词表大小(与实际任务词表一致，默认30000)
            d_model:int = 512,      # 模型维度 (与Encoder Layer一致，论文默认512)
            num_heads:int = 8,      # 注意力头数 (与Encoder Layer一致)
            d_ff:int = 2048,        # FFN隐藏层维度(与Encoder Layer一致)
            num_layers:int = 6,     # Encoder Layer 堆叠数(论文默认6层)
            max_len:int = 5000,     # 最大序列长度(用于预先生成位置编码，默认5000)
            dropout:float = 0.1,    # Dropout概率(全局统一，与前文一致)
            pad_token_id:int = 0    # Padding Token的 ID(默认0，与实际数据一致)
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        self.num_layers = num_layers

        # -------------- 输入层1:Token Embedding(词元嵌入) ---------------------
        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size,   # 词表大小
            embedding_dim= d_model,      # 嵌入维度(与d_model一致)
            padding_idx = pad_token_id  # 指定padding Token的ID，避免更新其嵌入权重
        )

        # --------------- 输入层2:Positional Encoding(位置编码) --------------------
        class PositionalEncoding(nn.Module):
            def __init__(self,d_model,max_len,dropout):
                super().__init__()
                self.dropout = nn.Dropout(p=dropout) # 位置编码后的Dropout(输入层位置)
                self.d_model = d_model

                # 预先生成所有位置的编码：(max_len,d_model)
                pe = torch.zeros(max_len,d_model)
                # 生成位置向量 (max_len,1),方便广播
                position = torch.arange(0,max_len,dtype=torch.float).unsqueeze(1)
                # 生成频率项:(d_model/2,)避免直接计算大数幂，提升数值稳定性
                div_term = torch.exp(torch.arange(0,d_model,2).float()*(-math.log(10000.0)/d_model))

                # 填充PE矩阵：偶数维度用sin,奇数维度用cos
                pe[:,0::2] = torch.sin(position * div_term)
                pe[:,1::2] = torch.cos(position * div_term)

                # 增加批次维度:(1,max_len,d_model), 方便与embedding广播相加
                pe = pe.unsqueeze(0)

                # 注册为buffer，不参与梯度更新，随模型保存/加载
                self.register_buffer('pe',pe)

            def forward(self,x):
                # 融合位置编码：x (Embedding)+ pe(位置编码) ,只取前L个位置
                x = x + self.pe[:,:x.size(1),:]
                # 位置编码后的Dropout (输入层位置)
                return self.dropout(x)

        self.positional_encoding = PositionalEncoding(d_model,max_len,dropout)

        # -------------------- 核心层：堆叠N个Encoder Layer ---------------
        # 使用 nn.ModuleList管理，支持多层并行训练，每层拥有独立可学习参数
        self.layers = nn.ModuleList([
            EncoderLayer(d_model,num_heads,d_ff,dropout) # 调用前面实现的单个 Encoder Layer
            for _ in range(num_layers)
        ])

        # -------------------- 输出层：最终层归一化(可选，稳定输出特征分布) ------------------
        self.final_norm = nn.LayerNorm(d_model)


    def forward(self,input_ids:torch.Tensor) -> torch.Tensor:
        '''
        完整 Encoder 前向传播 (端到端)
        Args:
            input_ids: 输入Token ID序列,维度(B,L) -> B=批大小,L=序列长度
        Returns:
            output:上下文表示，维度(B,L,d_model) -> 每个Token对应一个d_model维的上下文向量
        '''
        # --------------------- 步骤1:生成Padding Mask，屏蔽无效位置 -------------------
        # 维度转换：(B,L) -> (B,1,1,L),适配多头注意力的维度广播
        mask = (input_ids != self.pad_token_id).unsqueeze(1).unsqueeze(2).float()

        # --------------------- 步骤2:Token Embedding + 缩放 + 位置编码 -----------------
        # 1. Token Embedding：(B,L) -> (B,L,d_model) 
        x = self.token_embedding(input_ids)
        # 2.缩放：乘以\sqrt{d_model}，使embedding与位置编码的量级匹配(避免偏向某一种信息)
        x = x * (self.d_model ** 0.5)
        # 3.融合位置编码:(B,L,d_model) + (1,L,d_model)通过广播相加，添加Dropout
        x = self.positional_encoding(x)

        # ----------------------步骤3:逐层通过N个Encoder Layer------------------------
        # 循环遍历所有Encoder Layer，传递输入x和mask，每一层输出作为下一层的输入
        for layer in self.layers:
            x = layer(x,mask)

        # ---------------------- 步骤4:最终层归一化，输出上下文表示 ---------------------
        x = self.final_norm(x)
        return x




# 测试代码 (验证单个 Encoder Layer 功能)
if __name__ == '__main__':
    # 1.初始化单个 Encoder Layer (使用论文默认参数)
    encoder = TransformerEncoder(
        vocab_size = 30000,
        d_model = 512,
        num_heads = 8,
        d_ff = 2048,
        num_layers = 6, # 论文默认6
        max_len = 5000,
        dropout = 0.1,
        pad_token_id = 0
    )

    # 2.模拟输入：Token ID 序列 (B=4,L=32),模拟padding (不同样本的padding长度不同)
    input_ids = torch.randint(1,30000,(4,32)) # Token ID 范围：1～29999 (排除pad_token_id = 0)
    input_ids[0,25:] = 0 # 第一个样本：后7个位置为padding
    input_ids[1,28:] = 0 # 第二个样本：后4个位置为padding
    input_ids[2,18:] = 0 # 第三个样本：后14个位置为padding
    input_ids[3,:] = torch.randint(1,30000,(32,)) # 第四个样本：无padding

    # 3.前向传播，端到端处理
    output = encoder(input_ids)

    # 4.打印结果，验证维度和功能
    print(f'完整 Encoder 输入形状 (Token ID):{input_ids.shape}') # 预期 [4,32]
    print(f'完整 Encoder 输出形状 (上下文表示):{output.shape}')   #  预期 [4,32,512]

    # 5.统计参数量 (与论文一致，约4400万)
    total_params = sum(p.numel() for p in encoder.parameters())
    print(f'完整 Encoder 总参数量：{total_params}')