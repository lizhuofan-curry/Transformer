import math
import torch
import torch.nn as nn

class MultiHeadCrossAttention(nn.Module):
    '''
    解码器的交叉注意力层 (Encoder-Decoder Attention)
    这是连接编码器和解码器的核心桥梁，作用是：
    让解码器在生成目标token的时候,能够动态地“回看”编码器的原序列，
    根据当前要生成的词,找到原序列中最相关的信息,实现语义对齐(比如翻译中的词对齐
    '''
    def __init__(self,d_model,n_heads):
        '''
        Args:
            d_model:Transformer的统一模型维度,原论文为512
            n_heads:注意力头的数量，原论文中为8
        '''
        super().__init__()
        # 保证模型维度可以被头数整除，每个头的维度保持一致
        assert d_model % n_heads ==0  # d_model必须能被n_heads整除
        self.n_heads = n_heads  # 注意力头的数量
        self.d_k = d_model // n_heads # 每个注意力头的维度，原论文中512 / 8 =64

        # 三个投影层：和自注意力不同！Q/K/V来自不同的输入
        # 1.W_q：对解码器的隐藏状态做投影，生成Query
        #   Query代表：解码器当前要查询什么(比如我现在要找猫对应的翻译)
        self.W_q = nn.Linear(d_model,d_model)

        # 2.W_k:对编码器的输出做投影，生成Key
        # 3.W_v:对编码器的输出做投影，生成Value
        #   Key/Value代表:编码器提供的“记忆库”，里面存着原序列的所有语义信息
        self.W_k = nn.Linear(d_model,d_model)
        self.W_v = nn.Linear(d_model,d_model)

        # 输出投影层，把多头结果合并后，投影返回d_model的维度
        self.W_o = nn.Linear(d_model,d_model)

    def forward(self,dec_hidden,enc_output,src_mask=None):
        '''
        前向传播:计算交叉注意力
        Args:
            dec_hidden: 解码器前一个子层的输出(也就是掩码自注意力的输出)
                        形状为(batch_size,S_tgt,d_model),S_tgt是目标序列长度
                        这个输入用来生成Query，代表解码器当前的查询需求
            enc_output: 编码器的最终输出，也就是整个原序列处理完的语义记忆
                        形状为 (batch_size,S_src,d_model),S_src是原序列的长度
                        这个输入用来生成key和Value,作为解码器的记忆库
            src_mask:   原序列的Padding掩码,形状为(batch,1,1,S_src)
                        用来屏蔽原序列中填充的<PAD>无效位置，不让模型关注这些噪声
        '''    
        # 获取维度信息
        B,S_tgt,D = dec_hidden.shape    # B=批次大小，S_tgt=目标序列长度，D=模型维度
        S_src = enc_output.shape[1]     # S_src = 原序列长度

        # 1.步骤1:投影Q/K/V+ 拆分多头
        # 这是和自注意力唯一的区别：
        # 自注意力里Q/K/V都来自同一个输入，而这里:
        # Q 来自解码器的隐藏状态 (我要查什么)
        # K/V 来自编码器的输出  (我从哪里查)
        Q = self.W_q(dec_hidden).view(B,S_tgt,self.n_heads,self.d_k).transpose(1,2)
        K = self.W_k(enc_output).view(B,S_src,self.n_heads,self.d_k).transpose(1,2)
        V = self.W_v(enc_output).view(B,S_src,self.n_heads,self.d_k).transpose(1,2)
        # 拆分后的维度：
        # Q:(B,n_heads,S_tgt,d_k) -> 每个头，每个目标Token的查询
        # K/V (B,n_heads,S_src,d_k) -> 每个头，每个源Token的记忆

        # 步骤2:计算缩放点积注意力分数
        # Q @ K^T:计算每个目标token的Query，和每个源Token的Key的相似度
        # 结果的形状是 (B,n_heads,S_tgt,S_src)
        # 这个矩阵的每一行，代表一个目标token，对所有源token的注意力分数
        # 比如:第i行，第j列的分数，将代表生成第i个目标词时，对原序列第j个词的关注度
        scores = torch.matmul(Q,K.transpose(-2,-1)) / math.sqrt(self.d_k)

        # 步骤3:应用源序列的padding掩码
        # 注意:这里我们不需要因果掩码！！！
        # 因为原序列是已经完整输入的，不存在“未来信息”，所有位置都是可见的
        # 我们只需要屏蔽原序列里的padding无效位置就可以了
        if src_mask is not None:
            # 把源序列里Padding的位置的分数改成负无穷，Softmax后权重为0
            scores = scores.masked_fill(src_mask==0,float('-inf')) 

        # 步骤4:Softmax得到注意力权重，加权求和Value
        # 对分数做Softmax,得到0～1之间的注意力权重，所有源位置的权重和为1
        attn_weights = torch.softmax(scores,dim=-1)
        # 用注意力权重对源序列的Value做加权求和，得到每个目标Token的注意力输出
        # 这一步就相当于:根据当前查询，从记忆库里取出最相关的信息
        attn_output = torch.matmul(attn_weights,V)

        # 步骤5:合并多头，投影输出
        # 把之前拆分的多头维度合并回来，恢复为原来的维度
        attn_output = attn_output.transpose(1,2).contiguous().view(B,S_tgt,D)
        # 最后通过输出投影层，将多头结果映射回d_model维度
        return self.W_o(attn_output),attn_weights


if __name__ == "__main__":
    # 实例化多头交叉注意力层
    cross_attn = MultiHeadCrossAttention(d_model=512, n_heads=8)

    # 模拟解码器隐藏状态 (B=2, S_tgt=5, d_model=512) 与编码器输出 (B=2, S_src=4, d_model=512)
    dec_hidden = torch.randn(2, 5, 512)
    enc_output = torch.randn(2, 4, 512)
    # 模拟源序列 Padding 掩码 (B=2, 1, 1, S_src=4)，第 1 条样本末尾为 PAD
    src_mask = torch.tensor([[[[1, 1, 1, 0]]], [[[1, 1, 1, 1]]]], dtype=torch.float32)

    # 前向传播
    output, attn_weights = cross_attn(dec_hidden, enc_output, src_mask=src_mask)

    print("dec_hidden shape:", dec_hidden.shape)
    print("enc_output shape:", enc_output.shape)
    print("output shape:", output.shape)
    print("attn_weights shape:", attn_weights.shape)
