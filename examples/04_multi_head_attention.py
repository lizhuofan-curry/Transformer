import math
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttention(nn.Module):
    '''
    多头注意力机制(MultiHeadAttention)对Pytorch完整实现
    参数说明：
       d_model:模型的总隐藏层维度，默认512（transformer论文中的标准配置）
       num_heads:并行的注意力头数量，默认8（transformer论文中的标准配置）
    '''
    def __init__(self,d_model:int = 512,num_heads:int = 8):
        super().__init__()
        # 维度校验：总维度必须能被头数整除，才能均匀拆分每个头的维度
        assert d_model % num_heads == 0 # d_model 必须能被num_heads整除

        self.d_model = d_model      # 模型总隐藏维度
        self.num_heads = num_heads  # 注意力头数量
        self.d_k = d_model // num_heads # 每个注意力头的维度，总维度均分后得到 512/8 = 64

        # 三个线性投影层：分别对 Query，Key，Value做线性变换
        # 这里将所有头的投影合并成一个大矩阵，而非为每个头单独创建层，大幅提高计算效率
        # 输入输出维度均为 d_model,先完成所有头的投影，后续再拆分
        self.W_q = nn.Linear(d_model,d_model)
        self.W_k = nn.Linear(d_model,d_model)
        self.W_v = nn.Linear(d_model,d_model)

        # 输出投影层，将拼接后的多头注意力结果再次做线性变换，融合不同头学习到的信息
        self.W_o = nn.Linear(d_model,d_model)

    def forward(
            self,
            query:torch.Tensor, # Query张量，形状为(batch_size,seq_len_q,d_model)
            key:torch.Tensor,   # Key张量，形状为(batch_size,seq_len_k,d_model)
            value:torch.Tensor, # Value张量，形状为(batch_size,seq_len_v,d_model)
            mask:torch.Tensor= None # 可选掩码张量，用于屏蔽不需要关注的位置，形状与scores广播
    ) -> torch.Tensor:
        '''
        多头注意力的前向传播过程

        返回：
            torch.Tensorc:多头注意力的最终输出，形状为（batch_size,seq_len_q,d_model）
        '''
        B = query.size(0)  # 获取批次大小(batch_size)

        # Step 1: 对输入的Q，K，V做线性投影
        # 输入维度：(B,seq_len,d_model)
        # 输出维度：(B,seq_len,d_model),这里先完成所有头的投影，后续再拆分到不同头
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)

        # Step 2: 拆分多头，将总维度拆分为 [头数，每个头的维度]
        # 操作流程：
        # 1.view拆分：将最后一维 d_model 拆分为 (num_heads,d_k),得到(B,seq_len,num_heads,d_k)
        # 2.transpose交换维度，将头的维度移到第二维，让每个头的注意力计算可以并行，利用批量矩阵乘法加速
        Q = Q.view(B,-1,self.num_heads,self.d_k).transpose(1,2)
        K = K.view(B,-1,self.num_heads,self.d_k).transpose(1,2)
        V = V.view(B,-1,self.num_heads,self.d_k).transpose(1,2)

        # Step 3: 计算缩放点积注意力(Scaled Dot-Product Attention)
        d_k = self.d_k
        # 计算Q和K的点积，然后做缩放，除以 sqrt(d_k)
        # 缩放的核心原因：当d_k较大时，Q和K的点积结果方差会过大，导致softmax后梯度极小，缩放后可以稳定梯度
        # 维度变换：Q（B，h,L,d_k）* K.transpose(-2,-1) -> socres(B,num_heads,L,S)
        # 其中L是query的序列长度，S是Key的序列长度，Scores表示每个头中query对每个key的原始分数
        scores = torch.matmul(Q,K.transpose(-2,-1))/math.sqrt(d_k)
        # scores 维度：(B,num_heads,L,S)

        # 应用Mask：如果传入掩码，将掩码的位置的分数设置为负无穷
        # 这样softmax之后这些位置的注意力权重会趋近于0，模型就不会关注这些位置
        # 常见的Mask类型：
        # 1.Padding Mask：屏蔽填充的padding位置，避免模型关注无意义的填充符
        # 2.Look- ahead Mask（未来掩码）：解码自注意力中，屏蔽当前位置之后的位置，防止模型看到未来的信息
        if mask is not None:
            scores = scores.masked_fill(mask==0,float('-inf'))

        # 对分数做softmax归一化，得到注意力权重，保证每个query对所有key的权重之和为1
        # dim=-1表示在最后一维（key的序列长度维度）做归一化
        attn_weights = F.softmax(scores,dim=-1)  # (B,num_heads,L,S)

        # 用注意力权重对value做加权求和，得到每个头的注意力输出
        # 维度变换 attn_weights(B,h,L,S) * v(B,h,S,d_k) -> attn_output(B,h,L,d_k)
        attn_output = torch.matmul(attn_weights,V) # (B,num_heads,L,d_k)

        # Step 4:拼接多头的结果，恢复总维度
        # 操作流程：
        # 1.transpose交换维度：将头的维度移回序列长度后，得到(B,L,num_heads,d_k)
        # 2.contiguous(): 将transpose后的非连续内存转为连续(transpose会改变内存布局，view要求内存连续)
        # 3.view():合并维度，将 num_heads * d_k 合并为 d_model,完成所有头结果的拼接
        attn_output = attn_output.transpose(1,2).contiguous().view(B,-1,self.d_model)

        # Step 5:最终输出投影，对拼接后的结果做线性变换，融合不同头学习到的信息
        output = self.W_o(attn_output) # (B,L,d_model)
        return output


if __name__ == "__main__":
    # 模拟输入：B=2（批大小），L=10（序列长度），d_model=512（模型维度）
    d_model = 512
    num_heads = 8
    mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads)

    x = torch.randn(2, 10, d_model)
    output = mha(x, x, x)  # 自注意力：Q、K、V 来自同一输入

    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    print(f"注意力头数: {mha.num_heads}, 每个头的维度 d_k: {mha.d_k}")



