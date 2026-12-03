import torch
def create_padding_mask(input_token_ids:torch.Tensor,pad_token_id:int=0)->torch.Tensor:
    '''
    生成填充掩码(Padding Mask),适配多头注意力机制输入

    完全匹配你提供的掩码工作流程：
    1. 先标记出输入序列中那些是无意义的<PAD>填充位
    2. 生成的掩码会配合你的注意力代码，把padding位置的注意力分数置为-∞
    3. 经过Softmax后，这些位置的注意力权重自动变为0，彻底屏蔽无效信息

    参数：
        input_token_ids:输入的Token ID 序列，形状为 [batch_size,seq_len]
            每个元素是词表中的token_id，padding位置的id等于‘pad_token_id’
        pad_token_id:填充占位符<PAD>对应的Token ID，默认值为0（和之前的测试用例对齐）
    返回：
        torch.Tensor:填充掩码张量,形状为[batch_size,1,1,seq_len]
        张量取值含义：
        - 1 -> 该位置是有效Token,保留注意力分数
        - 0 -> 该位置是Padding填充位，需要屏蔽注意力
        该形状会自动通过广播机制，适配代码中注意力分数 (B,num_heads,L,S)的维度
    '''
    # 第一步：标记有效位置：非padding的位置标记为1，padding的位置标记为0
    valid_position_mask = (input_token_ids != pad_token_id)

    # 第二步：拓展维度，适配多头注意力的广播要求
    # 新增两个维度，分别对应「注意力头维度」「Query序列长度维度」
    # 最终形状自动适配代码要求的 (B, 1, 1, S) 广播格式
    padding_mask = valid_position_mask.unsqueeze(1).unsqueeze(2)

    return padding_mask


if __name__ == "__main__":
    input_token_ids = torch.tensor([
        [12, 34, 56, 0, 0],
        [78, 90, 11, 22, 0],
    ])
    padding_mask = create_padding_mask(input_token_ids)
    print("输入形状:", input_token_ids.shape)
    print("输出形状:", padding_mask.shape)
    print("掩码内容:\n", padding_mask)