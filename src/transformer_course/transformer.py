import io
import torch
import torch.nn as nn

from transformer_course.encoder import TransformerEncoder
from transformer_course.decoder import TransformerDecoder

class TransformerOutputLayer(nn.Module):
    '''
    Transformer 输出投影层(即 Linear + Softmax的 Linear部分)
    作用:将Decoder输出的语义特征向量(d_model维)投影到词表空间(vocab_size)得到原始未归一化打分(Logits)
    说明:
    1.训练时不在此层做 Softmax,因为 nn.CrossEntropyLoss 内部自带数值更稳定的 log_softmax + nll_loss
    2.推理时再根据解码策略决定是否对最后一个时间步 logits[:,-1,:] 手动执行 Softmax
    3.不加偏置(bias=False),保证权重矩阵形状严格为(vocab_size,d_model)，可与Embedding层做 Weight Tying
    '''
    def __init__(
            self,
            d_model:int,
            vocab_size:int,
            shared_embedding_weights:nn.Parameter = None
    ):
        super().__init__()
        # 线性投影层:(B,L_tgt,d_model) -> (B,L_tgt,vocab_size)
        self.projection = nn.Linear(d_model,vocab_size,bias=False)

        # 如果传入了目标词嵌入权重，则直接共享同一块内存(Weight Tying)
        if shared_embedding_weights is not None:
            self.projection.weight = shared_embedding_weights

    def forward(self,x:torch.Tensor) -> torch.Tensor:
        '''
        Args:
            x:Decoder 最终输出特征，维度 (B,L_tgt,d_model)
        Returns:
            logits:词表原始打分(未经过Softmax),维度(B,L_tgt,vocab_size)
        '''
        return self.projection(x)

class Transformer(nn.Module):
    '''
    完整 Transformer Encoder- Decoder 模型(端到端组装)
    核心组成:
    1.TransformerEncoder:读取源序列，提取上下文语义记忆 enc_output:(B,L_src,d_model)
    2.TransformerDecoder:结合已生成目标序列与 enc_output,输出解码特征:(B,L_tgt,d_model)
    3.TransformerOutputLayer:将解码特征投影为词表大小的对数几率 logits:(B,L_tgt,tgt_vocab_size)
    '''
    def __init__(
            self,
            src_vocab_size:int = 30000,  # 源语言词表大小 (论文默认为 30000)
            tgt_vocab_size:int = 30000,  # 目标语言词表大小 (论文默认为 30000)
            d_model:int = 512,           # 模型统一维度 (论文默认为 512)
            num_heads:int = 8,           # 多头注意力头数 (论文默认为 8)
            d_ff:int = 2048,             # FFN 隐藏层维度 (论文默认 2048 = 4 * d_model)
            num_encoder_layers:int = 6,  # Encoder 堆叠层数 (论文默认 6)
            num_decoder_layers:int = 6,  # Decoder 堆叠层数 (论文默认 6)
            max_len:int = 5000,          # 最大序列长度 (位置编码预计算上限)
            dropout:float=0.1,           # 全局统一 Dropout 概率
            pad_token_id:int = 0,        # Padding Token 的 ID 默认0
            tie_weights: bool = True,    # 是否启用 Weight Tying (Decoder词嵌入与输出层共享权重) 
    ):
        super().__init__()
        self.d_model = d_model
        self.pad_token_id = pad_token_id
        self.tie_weights = tie_weights

        # ---------------- 组件1:完整编码器(TransformerEncoder) ------------
        self.encoder = TransformerEncoder(
            vocab_size=src_vocab_size,
            d_model = d_model,
            num_heads=num_heads,
            d_ff = d_ff,
            num_layers = num_encoder_layers,
            max_len = max_len,
            dropout=dropout,
            pad_token_id=pad_token_id

        )

        # ----------------- 组件2:完整解码器(TransformerDecoder) --------------
        self.decoder = TransformerDecoder(
            vocab_size= tgt_vocab_size,
            d_model = d_model,
            num_heads=num_heads,
            d_ff = d_ff,
            num_layers=num_decoder_layers,
            max_len=max_len,
            dropout=dropout,
            pad_token_id=pad_token_id
        )

        # ---------------- 组件3:词表线性输出层 (TransformerOutputLayer) -----------
        # 若开启 tie_weights,则直接让输出投影矩阵与 Decoder 词嵌入矩阵共用同一块内存
        shared_weight = self.decoder.token_embedding.weight if tie_weights else None
        self.output_layer = TransformerOutputLayer(
            d_model= d_model,
            vocab_size= tgt_vocab_size,
            shared_embedding_weights=shared_weight
        )

        # ---------------- 组件4:统一参数初始化与 <PAD> 行清零 ------------
        self._init_parameters()
        self._zero_padding_embeddings()

    def _init_parameters(self):
        '''
        Xavier 均匀初始化:对所有二维及以上的权重矩阵进行初始化
        1 维向量 (如 bias,LayerNorm 的 gamma/beta) 保持 Pytorch 默认值
        '''
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def _zero_padding_embeddings(self):
        '''
        收尾保护:_init_parameters()会重随机整张 Embedding 表
        这里将 Encoder 和 Decoder 中 <PAD> 对应那一行重新清零，保持 padding_idx 的本意
        '''
        if self.pad_token_id is not None:
            with torch.no_grad():
                self.encoder.token_embedding.weight[self.pad_token_id].zero_()
                self.decoder.token_embedding.weight[self.pad_token_id].zero_()

    def make_src_mask(self,src_ids: torch.Tensor) -> torch.Tensor:
        '''
        根据源序列 Token ID 自动生成 Padding 掩码 供 Decoder交叉注意力使用
        Args: 
            src_ids: 源序列 Token ID,维度 (B,L_src)
        Returns:
            src_mask: 布尔掩码，维度 (B,1,1,L_src) -> True 表示有效词,False 表示 <PAD>
        '''
        return (src_ids != self.pad_token_id).unsqueeze(1).unsqueeze(2)

    def encode(self,src_ids:torch.Tensor)-> torch.Tensor:
        '''
        单独运行编码器(自回归推理时,源序列只需编码一次,后续每步 decode 重复复用该结果)
        Args:
            src_ids:源序列 Token ID 维度(B,L_src)
        Returns:
            enc_output:源序列上下文语义记忆,维度(B,L_src,d_model)
        '''
        return self.encoder(src_ids)

    def decode(
            self,
            tgt_ids:torch.Tensor,
            enc_output:torch.Tensor,
            src_mask:torch.Tensor = None,
            tgt_mask:torch.Tensor = None
    ) -> torch.Tensor:
        '''
        单独运行解码器 + 词表输出投影 (循环推理每一步生成新的 Token时调用)
        Args:
            tgt_ids: 已生成的目标序列 (含<BOS>),维度 (B,L_tgt)
            enc_output:编码器输出记忆，维度(B,L_src,d_model)
            src_mask:源序列 Padding 掩码，维度 (B,1,1,L_src)
            tgt_mask:可选目标组合掩码，维度 (B,1,L_tgt,L_tgt);为 None时 Decoder自动生成
        Returns:
            logits:每个位置对目标词表的打分,维度 (B,L_tgt,tgt_vocab_size)
        '''
        dec_output = self.decoder(
            tgt_ids,
            enc_output,
            tgt_mask = tgt_mask,
            src_mask = src_mask
        )
        return self.output_layer(dec_output)

    def forward(
            self,
            src_ids: torch.Tensor,
            tgt_ids: torch.Tensor,
            src_mask: torch.Tensor = None,
            tgt_mask: torch.Tensor = None
    ) -> torch.Tensor:
        '''
        完整 Transformer 训练前向传播 (端到端一次并行计算所有目标位置)
        Args:
            src_ids:源序列 Token ID,维度：(B,L_src)
            tgt_ids:右移一位后的目标输入序列，(开头带<BOS>),维度 (B,L_tgt)
            src_mask:可选源序列 Padding 掩码;不传时自动根据 pad_token_id 生成
            tgt_mask:可选目标组合掩码;不传时 Decoder 内部自动生成因果 + Padding掩码
        Returns:
            logits:词表预测打分，维度 (B,L_tgt,tgt_vocab_size)
        '''
        # ---------------- 步骤1:自动生成源序列 Padding 掩码 ----------------
        if src_mask is None:
            src_mask = self.make_src_mask(src_ids)

        # ---------------- 步骤2:编码源序列，提取语义记忆 ------------------
        enc_output = self.encoder(src_ids)

        # ---------------- 步骤3:解码目标序列并投影到词表空间 ----------------
        logits = self.decode(tgt_ids,enc_output,src_mask=src_mask,tgt_mask=tgt_mask)

        return logits


# 测试代码 (验证完整 Transformer 功能，Weight Tying 参数节省与模型序列化)
if __name__ == '__main__':
    # 固定随机种子 42
    torch.manual_seed(42)

    # 1.实例化带 Weight Tying 的完整 Transformer (论文 Base 默认参数)
    model_tied = Transformer(
        src_vocab_size=30000,
        tgt_vocab_size=30000,
        d_model=512,
        num_heads=8,
        d_ff=2048,
        num_encoder_layers=6,
        num_decoder_layers=6,
        max_len=5000,
        dropout=0.1,
        pad_token_id=0,
        tie_weights=True
    )
    # 切换到推理模式
    model_tied.eval()

    # 2.构造带 <PAD> 的模拟源序列 (B=4,L_src=32) 与目标输入序列(B=4,L_tgt=20)
    src_ids = torch.randint(1,30000,(4,32))
    src_ids[0,25:] = 0
    src_ids[2,18:] = 0

    tgt_ids = torch.randint(1,30000,(4,20))
    tgt_ids[0,15:] = 0
    tgt_ids[1,18:] = 0

    # 3.端到端前向传播测试:
    with torch.no_grad():
        logits = model_tied(src_ids,tgt_ids)
        # 验证拆分调用 encode + decode 与 forward 结果完全一致
        src_mask = model_tied.make_src_mask(src_ids)
        enc_output = model_tied.encoder(src_ids)
        logits_split = model_tied.decode(tgt_ids,enc_output,src_mask=src_mask)

    print(f'完整 Transformer 源输入形状 (src_ids): {src_ids.shape}')     # 预期 [4, 32]
    print(f'完整 Transformer 目标输入形状 (tgt_ids): {tgt_ids.shape}')   # 预期 [4, 20]
    print(f'完整 Transformer 输出形状 (logits): {logits.shape}')         # 预期 [4, 20, 30000]
    # 只要每一个位置几乎相等（误差小于千万分之一）就算通过”
    assert torch.allclose(logits, logits_split), 'forward 与 encode+decode 输出不一致！'
    print('encode + decode 拆分调用一致性验证通过！')

    # 4. 验证 <PAD> 行清零与 Weight Tying 内存共享
    assert torch.all(model_tied.encoder.token_embedding.weight[0] == 0)
    assert torch.all(model_tied.decoder.token_embedding.weight[0] == 0)
    assert model_tied.output_layer.projection.weight is model_tied.decoder.token_embedding.weight
    print('Weight Tying 内存共享与 <PAD> 清零验证通过！')

     # 5. 对比开启/关闭 Weight Tying 的总参数量 (注意 PyTorch 按唯一 Parameter 对象去重统计)
    model_untied = Transformer(
        src_vocab_size=30000,
        tgt_vocab_size=30000,
        d_model=512,
        num_heads=8,
        d_ff=2048,
        num_encoder_layers=6,
        num_decoder_layers=6,
        max_len=5000,
        dropout=0.1,
        pad_token_id=0,
        tie_weights=False
    )

    tied_params = sum(p.numel() for p in set(model_tied.parameters()))
    untied_params = sum(p.numel() for p in set(model_untied.parameters()))
    print(f'开启 Weight Tying 总参数量: {tied_params:,}')
    print(f'关闭 Weight Tying 总参数量: {untied_params:,}')
    print(f'Weight Tying 节省参数量: {untied_params - tied_params:,}')  # 预期 30000 * 512 = 15,360,000

    # 6. 验证 torch.save 序列化无报错
    # 训练完模型通常用 torch.save(model, 'model.pt') 存到硬盘里；这里测试只是想验证“这个模型能不能正常打包保存，会不会报错”。
    buffer = io.BytesIO() # 在电脑内存里临时开一块“假文件缓冲区”，假装成硬盘上的 .pt 文件让 torch.save 往里写。
    torch.save(model_tied, buffer)
    print(f'torch.save 模型序列化成功 (字节数: {len(buffer.getvalue()):,})')
