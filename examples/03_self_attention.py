import torch
import torch.nn.functional as F

def scaled_dot_product_attention(
        query:torch.Tensor,  # (B,L_q,d_k),查询矩阵，B为批大小，L_q为查询序列长度
        key:torch.Tensor,    # (B,L_k,d_k),键矩阵，L_k为键序列长度
        value:torch.Tensor,  # (B,L_k,d_v),值矩阵，d_v为值长度
        mask:torch.Tensor=None
) -> tuple[torch.Tensor,torch.Tensor]:
    '''
    计算 Scale Dot- Product Attention
     Returns:
        outputs: (B,L_q,d_v) 注意力输出
        attention_weights: (B,L_q,L_k) 注意力权重矩阵
    '''
    d_k = query.size(-1) # 获取每个注意力头的维度d_k

    # Step 1: 计算Attention分数，维度从(B,L_q,d_k) * (B,d_k,L_k) -> (B,L_q,L_k)
    scores = torch.matmul(query,key.transpose(-2,-1)) / torch.sqrt(torch.tensor(d_k,dtype=torch.float32))

    # Step 2: 应用Mask (可选)
    if mask is not None:
        scores = scores.masked_fill(mask==0,float('-inf'))

    # Step 3: Softmax归一化，得到注意力权重
    attention_weights = F.softmax(scores,dim=-1)

    # Step 4: 加权求和，得到注意力输出
    output = torch.matmul(attention_weights,value)

    return output,attention_weights