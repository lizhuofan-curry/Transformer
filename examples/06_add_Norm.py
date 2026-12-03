# 分别实现 Post_Norm 和 Pre_Norm 版本的残差连接+层归一化

import torch
import torch.nn as nn

class AddNorm(nn.Module):
    '''残差连接+层归一化（Post_Norm 版本，原始论文）'''
    def __init__(self,d_model:int,dropout:float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model) #层归一化
        self.dropout = nn.Dropout(dropout)      #防止过拟合

    def forward(self,x:torch.Tensor,sublayer_output:torch.Tensor)->torch.Tensor:
        '''
        Args:
            x:残差连接的输入 (B,L,d_model)
            sublayer_output:子层输出 (B,L,d_model)
        '''
        # 残差连接 + dropout + 层归一化
        return self.layer_norm(x + self.dropout(sublayer_output))

class PreNormAddNorm(nn.Module):
    '''残差连接 + 层归一化 (Pre_Norm 版本，现代常用)'''
    def __init__(self,d_model:int,dropout:float=0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self,x:torch.Tensor,sublayer) -> torch.Tensor:
        '''
        Args:
            x:残差连接的输入 (B,L,d_model)
            sublayer: 子层函数或模块（如注意力层、前馈网络）
        '''
        # 1. 先对 x 归一化 -> 2. 送入子层计算 -> 3. Dropout -> 4. 残差相加
        return x + self.dropout(sublayer(self.layer_norm(x)))


if __name__ == "__main__":
    # 构造输入 (B=2, L=10, d_model=512) 和模拟子层
    d_model = 512
    x = torch.randn(2, 10, d_model)
    sublayer = nn.Linear(d_model, d_model)

    # 1. 测试 Post-Norm (AddNorm)
    post_norm = AddNorm(d_model=d_model, dropout=0.1)
    post_out = post_norm(x, sublayer(x))

    # 2. 测试 Pre-Norm (PreNormAddNorm)
    pre_norm = PreNormAddNorm(d_model=d_model, dropout=0.1)
    pre_out = pre_norm(x, sublayer)

    print("输入形状:", x.shape)
    print("Post-Norm (AddNorm) 输出形状:", post_out.shape)
    print("Pre-Norm (PreNormAddNorm) 输出形状:", pre_out.shape)
