import torch
import torch.nn as nn

# 超参数设置（与论文保持一致）
vocab_size = 30000  # 词表大小，即 v=30000
d_model = 512       # 模型维度，即 d_model=512

# 定义 Embedding层：将 Token ID 映射到 d_model 维向量
# num_embeddings: 词表大小，embedding_dim:嵌入维度
embedding = nn.Embedding(num_embeddings=vocab_size,embedding_dim=d_model)

# 模拟输入：Token IDs,形状为（B，L），即（批大小，序列长度）
# batch = 2（一次性处理2个样本），seq_len=10(每个样本包含10个Token)
# 取值范围 [0,vocab_size-1],排除 pad_token_id(此处默认 pad_token_id=0，暂不模拟padding)
input_ids = torch.randint(1,vocab_size,(2,10))    # 避免生成 0 （padding token）
print(f"输入 Token  IDs 形状:{input_ids.shape}")   # 输出 torch.Size([2,10])

# 计算 Embedding 并进行缩放
embedded = embedding(input_ids) # 未缩放的嵌入，形状为 （2，10，512）
embedded_scaled = embedded * (d_model ** 0.5) # 乘上 sqrt(d_model) 缩放
print(f'缩放后 Embedding 形状:{embedded_scaled.shape}') # 输出 torch.Size([2,10,512])

# 验证缩放效果
print(f'缩放前 Embedding 方差:{embedded.var().item():.4f}')
print(f'缩放后 Embedding 方差:{embedded_scaled.var().item():.4f}')
# 理想情况下 缩放后的方差接近 1
