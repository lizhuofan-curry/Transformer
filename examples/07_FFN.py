import torch
import torch.nn as nn

class PositionwiseFFN(nn.Module):
    def __init__(self,d_model:int = 512,d_ff:int = 2048,dropout: float = 0.1):
        super().__init__()
        # 第一步：升维 (512->2048)
        self.linear1 = nn.Linear(d_model,d_ff)
        # 第三步：降维 (2048->512)
        self.linear2 = nn.Linear(d_ff,d_model)

        self.dropout = nn.Dropout(dropout)
        # 第二步：激活函数(使用现代常用的GELU)
        self.activation = nn.GELU()

    def forward(self,x:torch.Tensor) -> torch.Tensor:
        # 按照 升维 -> 激活 -> 丢弃 -> 降维 的顺序执行
        return self.linear2(self.dropout(self.activation(self.linear1(x))))


if __name__ == "__main__":
    d_model = 512
    d_ff = 2048
    ffn = PositionwiseFFN(d_model=d_model, d_ff=d_ff)

    x = torch.randn(2, 10, d_model)
    output = ffn(x)

    print(f"输入形状: {x.shape}")
    print(f"中间隐藏层维度 d_ff: {d_ff}")
    print(f"输出形状: {output.shape}")