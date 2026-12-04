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
        # ------------------------------ 组件1:多头注意力(Self-Attention)-----------------------
        # 先定义单个注意力头的核心计算(Scale Dot-Product Attention)
        def scale_dot_product_attention(query,key,value,mask=None):
            d_k = query.size(-1)
            # 1.计算注意力分数:(B,h,L_q,d_k) * (B,h,d_k,L_k) -> (B,h,L_q,L_k)
            scores = torch.matmul(query,key.transpose(-2,-1))/torch.sqrt(torch.tensor(d_k,dtype=torch.float32))
            # 2.应用Padding Mask，屏蔽无效位置
            if mask is not None:
                scores = scores.masked_fill(mask==0,float('-inf'))
            # 3.Softmax归一化，得到注意力权重
            attn_weights = F.softmax(scores,dim=-1)
            # 4.注意力权重Dropout(可选，增强增则化)
            attn_weights = F.dropout(attn_weights,p = dropout,training=self.training)
            # 5.加权求和，得到单个头的输出
            output = torch.matmul(attn_weights,value)
            return output,attn_weights

        # 将局部函数绑定为示例属性，供forward调用(修复AttributeError的核心修改)
        self.scale_dot_product_attention = scale_dot_product_attention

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

# 测试代码 (验证单个 Encoder Layer 功能)
if __name__ == '__main__':
    # 1.初始化单个 Encoder Layer (使用论文默认参数)
    encoder_layer = EncoderLayer(
        d_model = 512,
        num_heads = 8,
        d_ff = 2048,
        dropout = 0.1
    )

    # 2.模拟输入：(B=4,L=32,d_model=512) ->4个样本，每个样本32个token，每个token512维
    x = torch.randn(4,32,512)

    # 3.模拟Padding Mask：(B=4,1,1,L =32),后7个位置padding(0),其余为有效位置(1)
    mask = torch.ones(4,1,1,32).float()
    mask[:,:,:,25:] = 0 # 模拟后7个位置为无效padding

    # 4.前向传播，验证维度一致性
    output = encoder_layer(x,mask)

    # 5.打印结果，验证输出维度与输入一致
    print(f'单个Encoder Layer 输入形状: {x.shape}')     # 预期 torch.size([4,32,512])
    print(f'单个Encoder Layer 输出形状: {output.shape}')# 预期 torch.size([4,32,512])
    print(f'单个Encoder Layer实现成功,维度一致')     