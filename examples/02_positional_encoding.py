import math
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self,d_model:int,max_len:int=5000,dropout:float=0.1):
        '''
        初始化正弦余弦函数位置编码
        Args:
            d_model: 模型维度，即每个token的嵌入维度
            max_len: 最大序列长度，用于预先生成所有位置的编码
            dropout: dropout概率，用于防止过拟合
        '''
        super().__init__()
        self.dropout = nn.Dropout(p = dropout)
        self.model = d_model

        print("=" * 60)
        print("=== 【初始化阶段】开始创建位置编码矩阵 ===")
        print("=" * 60)

        # 1.创建位置编码矩阵 PE：（max_len,d_model）
        # 初始化为全0矩阵，后续填充sin/cos值
        pe = torch.zeros(max_len,d_model)
        print(f"\n1.初始空PE矩阵创建完成")
        print(f". 形状:{pe.shape} -> 对应{max_len}个位置，每个位置{d_model}维向量")

        # 2.创建位置向量 pos: (max_len,1) ,形状为 (max_len,1)，方便广播
        position = torch.arange(0,max_len,dtype=torch.float).unsqueeze(1)
        print(f"\n2.位置向量 position 创建完成")
        print(f". 形状:{position.shape} -> 给每个位置生成一序号，增加维度方便后续广播")
        print(f". 前五个位置的序号: {position[:5,0].numpy()}")

        # 3.生成频率项 div_term : (d_model/2,)
        # 公式: div_term = 10000^(-2i/d_model) = exp(-2i * ln(10000)/d_model)
        # 这里用指数计算避免直接计算大数幂，提高数值稳定性
        div_term = torch.exp(torch.arange(0,d_model,2).float() * (-math.log(10000.0)/d_model))

        print(f'\n3.频率项div_term生成完成')
        print(f'.  形状:{div_term.shape} -> 每2个维度共享一个频率，所以长度是d_model/2')
        print(f'.  前3个频率值:{div_term[:3].numpy().round(6)}')
        print(f'.  频率随维度升高逐渐降低，实现不同的周期，让位置编码能区分远近位置')

        # 4.填充PE矩阵：偶数维度用sin，奇数维度用cos
        pe[:,0::2] = torch.sin(position * div_term) # 偶数维度（0，2，4，6 ....）
        pe[:,1::2] = torch.cos(position * div_term) # 奇数维度（1，3，5，7 ....）
        print(f'\n4.填充sin/cos值完成')
        print(f'.  PE矩阵形状:{pe.shape}')
        print(f'.  前2个位置，前6个维度的PE值:')
        print(f'.  {pe[:2,:6].numpy().round(4)}')
        print(f'.  可以看到：位置0的偶数都是0（sin(0)=0）,奇数维都是1（cos(0)=1），完全符合公式')

        # 5.增加批次维度：(max_len,d_model) -> (1,max_len,d_model)
        # 方便后续与 (B,L,d_model) 的Embedding进行广播相加
        pe = pe.unsqueeze(0)
        print(f'\n5.增加批次维度完成')
        print(f'.  新的PE形状:{pe.shape} -> 增加了批次维度，方便和输入做广播')

        # 6.注册为buffer:不参与梯度更新，但会随模型保存/加载
        # 因为位置编码的是固定的，无需训练，注册为buffer可避免被误当作可训练参数
        self.register_buffer('pe',pe)
        print(f'\n6.位置编码已注册为buffer，不会参与参数更新，会随模型一起保存')
        print('=' * 60)
        print('=== 【初始化阶段】完成 ===')
        print('=' * 60)

    def forward(self,x:torch.Tensor)->torch.Tensor:
        '''
        前向传播：将位置编码加到输入embedding上，并应用dropout
        Args：
            x: 输入Embedding，形状为 (B,L,d_model)
        Returns:
            融合信息后到Embedding，形状为 (B,L,d_model)
        '''
        print('\n' + '=' * 60)
        print('=== 【前向传播阶段】开始融合位置编码 ===')
        print('=' * 60)
        print(f'输入Embedding x 形状:{x.shape}')
        print(f'    批次大小B:{x.size(0)}, 序列长度L:{x.size(1)}, 模型维度d_model:{x.size(2)}')

        # 只取前L个位置的编码 (输入长度可能小于max_len)
        pe_slice = self.pe[:,:x.size(1),:]
        print(f'\n截取前{x.size(1)}个位置的编码(因为输入序列只有这么长)')
        print(f'截取后的PE形状:{pe_slice.shape}')

        # self.pe[:,:x.size(1),:] 形状:(1,L,d_model),与x广播相加
        x = x + pe_slice
        print(f'\n广播相加完成')
        print(f'. 相加后x的形状:{x.shape}')
        print(f'. 广播自动把PE的批次维度从1拓展到{x.size(0)},自动匹配了输入的批次大小')

        # 应用dropout，防止模型过度依赖位置编码
        x = self.dropout(x)
        print(f'\n应用dropout完成')
        print(f' 最终输出形状: {x.shape}')
        print('=' * 60)
        print('=== 【前向传播阶段】完成 ===')
        print('=' * 60)

        return x

# 测试代码（验证维度和功能）
if __name__ == "__main__":
    d_model = 512
    max_len = 100
    pe = PositionalEncoding(d_model=d_model,max_len=max_len)

    print('\n'+'-' * 60)
    print("开始测试前向传播，模拟输入2个样本，每个样本10个token")
    print('-' * 60)
    # 模拟输入Embedding : (B=2,L=10,d_model=512)
    x = torch.randn(2,10,512)
    output = pe(x)


    print('\n'+'-' * 60)
    print('测试结果汇总')
    print('-' * 60)
    print(f'输入形状:{x.shape}')
    print(f'输出形状:{output.shape}')
    print(f'预先生成的完整位置编码矩阵形状:{pe.pe.shape}')

    # 额外查看几个位置的编码，方便理解
    print("\n=== 位置编码示例(前3个位置，前6个维度) ===")
    for pos in range(3):
        pos_pe = pe.pe[0,pos,:6].numpy()
        print(f"位置{pos}:{pos_pe.round(4)}")

    print("\n 看完这些打印，你应该能理解：")
    print("1.位置编码是提前算好的，不需要训练")
    print("2.每个位置的编码都是唯一的，能区分不同的位置")
    print("3.通过广播机制，我们可以很方便的把位置编码加到任意批次的输入上")