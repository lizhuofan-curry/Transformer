import math
import torch
import torch.nn as nn

def create_combined_mask(seq_len,pad_mask):
    '''
    生成解码器自注意力的组合掩码：要求同时满足两个约束：
    1.因果约束:每个位置只能看到自己及之前的位置，不能偷看未来token
    2.Padding约束:忽略输入中填充的无效<PAD>位置，不参与注意力计算
    Args:
        seq_len:目标序列长度(当前批次中目标序列的最大长度)
        pad_mask = Padding掩码,形状为(batch_size,seq_len)
                   其中 True 表示该位置是有效token,False表示填充的<PAD>无效token
    Returns:
        combined_mask:组合后的最终掩码,形状为 (batch_size,1,seq_len,seq_len)
                                    可以直接输入到多头注意力层中，适配多头的维度广播
    '''
    # 步骤1:生成因果掩码(Causal Mask)
    # torch.tril:取下三角矩阵，下三角的位置=1(可见)，上三角的位置=0(遮蔽)
    # 例如 seq_len = 3 时，生成的矩阵为:
    # [1,0,0]
    # [1,1,0]
    # [1,1,1]
    # 这样就保证了：第i个位置只能看到前i个位置，无法看到后面的未来位置
    causal_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool, device=pad_mask.device)) # 形状:(seq_len,seq_len)

    # 步骤2:调整padding掩码的维度，用于广播
    # 原始 pad_mask形状：(B,seq_len)
    # 我们需要把它扩展为：(B,1,1,seq_len)这样才能和后面的因果掩码做广播
    # 新增的两个维度分别对应：多头维度(所有头共享一个padding掩码)，query序列长度
    pad_mask = pad_mask.bool().unsqueeze(1).unsqueeze(2) # 形状：(B,1,1,seq_len)

    # 步骤3:组合两个掩码
    # 把因果掩码拓展batch维度(1,1,seq_len,seq_len)
    # 然后与pad_mask做逻辑与：只有当两个掩码都为True时，该位置才是可见的
    # 也就是说：
    # 必须是当前及以前的位置(满足因果)
    # 必须不是padding的位置(满足有效token)
    # 两个条件同时满足，才能被注意力机制看到/
    combined_mask = causal_mask.unsqueeze(0).unsqueeze(0) & pad_mask

    return combined_mask