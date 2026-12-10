import random
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import CosineAnnealingLR,LinearLR,SequentialLR
from transformer_course.transformer import Transformer

# ==== 1.构造变长"序列翻转"训练数据(验证 Paddingg Mask + 交叉注意力对齐 ====
def generate_reverse_batch(
        batch_size:int,
        min_len:int = 4,
        max_len:int = 10,
        vocab_size:int = 50,
        pad_id:int = 0,
        bos_id:int = 1,
        eos_id:int = 2,
):
    '''
    生成一批长度随机的“序列翻转”训练数据,并用<PAD>补齐成矩阵张量
    例子:
        源序列 src:[12,35,7,0,0]  (0 为 <PAD>)
        目标全序列: [<BOS>,7,35,12,<EOS>,0,0]
        也就是当场产生对应的源序列和目标序列，不需要上网找对应数据来训练
    Returns:
        src_batch:(B,L_src_max)
        tgt_batch:(B,L_tgt_max) -> 后面送入模型前会错位拆成输入 tgt_in 和 答案 tgt_y
    '''

    src_list = []
    tgt_list = []

    for _ in range(batch_size):
        # 随机生成长度在[min_len,max_len]之间的整数序列(避开 0=<PAd>,1=<BOS>,2=<EOS>)
        length = random.randint(min_len,max_len)
        seq = [random.randint(3,vocab_size-1) for _ in range(length)]

        src_list.append(seq)
        # 目标序列:开头拼<BOS>,中间放翻转后的 seq[::-1],末尾拼 <EOS>
        tgt_list.append([bos_id]+ seq[::-1] + [eos_id])

    # 按当前批次里的最长序列，在短句末尾补 <PAD>(0)
    max_src = max(len(s) for s in src_list)
    max_tgt = max(len(t) for t in tgt_list)

    src_padded = [s + [pad_id] * (max_src - len(s)) for s in src_list]
    tgt_padded = [t + [pad_id] * (max_tgt - len(t)) for t in tgt_list]

    return torch.tensor(src_padded,dtype=torch.long),torch.tensor(tgt_padded,dtype=torch.long)

# === 2.贪心推理函数(用来对比训练前后的变化，看模型是否学会翻转并自己吐出<EOS>) ===
@torch.no_grad()
def greedy_infer(
    model:Transformer,
    src_ids:torch.Tensor,
    max_len:int = 20,
    bos_id:int =1,
    eos_id:int =2,
) -> list[int]:
    '''对单条源序列做贪心自回归生成'''
    model.eval()
    src_mask = model.make_src_mask(src_ids) # (1,1,1,L_src)
    enc_output = model.encode(src_ids)      # (1,L_src,d_model)

    # 从孤零零一个<BOS>起步
    # 维度: (B,tgt_len)=(1,1)
    tgt_ids = torch.tensor([[bos_id]],dtype=torch.long,device = src_ids.device)

    for _ in range(max_len - 1 ):
        logits = model.decode(tgt_ids,enc_output,src_mask=src_mask)
        next_token = logits[:,-1,:].argmax(dim=-1,keepdim=True)
        tgt_ids = torch.cat([tgt_ids,next_token],dim=1)
        if next_token.item() == eos_id:
            break
    # 剥掉最外层的 Batch 维度
    # tolist():把Pytorch张量转成普通Python列表list
    return tgt_ids[0].tolist()

# =============================3.主训练流程============================
if __name__ == '__main__':
    random.seed(42)
    torch.manual_seed(42)

    # ----------------------- 步骤1:基础配置与设备选择------------------------
    PAD_ID,BOS_ID,EOS_ID = 0,1,2
    VOCAB_SIZE = 50
    device = torch.device('cuda'if torch.cuda.is_available() else 'cpu')
    print(f'当前运行设备:{device}')

    # -------------------- 步骤2:示例化完整 Transformer 模型 -----------------
    # 这里用小号配置 (d_model=64,2层) 方便在 Mac CPU 上十几秒就能看到彻底收敛
    model = Transformer(
        src_vocab_size=VOCAB_SIZE,
        tgt_vocab_size=VOCAB_SIZE,
        d_model=64,
        num_heads=4,
        d_ff=256,
        num_encoder_layers=2,
        num_decoder_layers=2,
        max_len=100,
        dropout=0.1,
        pad_token_id=PAD_ID,
        tie_weights=True
    ).to(device)

    # -------------------- 步骤3:损失函数 (交叉熵 + 忽略 PAD + 标签平滑) --------------
    # 注意 model 输出的是原始打分 logits,nn.CrossEntropyLoss 内部自带稳定的 log_softmax
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID,label_smoothing=0.1)

    # --------------------------- 步骤4:优化器(Adamw)----------------------------
    peak_lr = 2e-3
    optimizer = torch.optim.AdamW(
        model.parameters(),     # 要修改的参数名单
        lr = peak_lr,           # 基础步幅(后面还会被 scheduler按Warmup和Cosine动态缩放)
        betas=(0.9,0.98),       # 两个历史记忆比重，第一个管方向惯性，第二个管波动平滑
        eps=1e-9,               # 防止除零
        weight_decay=0.01       # 权重衰减(每次更新时，顺手把参数本身往0拉回一点，防止瘦身过拟合)
    )

    # -------------------- 步骤5:学习率调度 (Warmup + Cosine 接力) ---------
    total_steps = 2000
    warmup_steps = 150   # 前 10% 步数线性升温热身

    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=1e-6 / peak_lr,
        total_iters=warmup_steps
    )
    consine_scheduler = CosineAnnealingLR(
        optimizer,
        T_max=total_steps - warmup_steps,
        eta_min=1e-5
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler,consine_scheduler],
        # 交接的步数里程碑
        milestones=[warmup_steps]
    )

    # 训练前先抽1条:未训练的随机权重应该会乱输出一串数字
    test_src = torch.tensor([[11,22,33,44,19]],dtype=torch.long,device=device)
    print(f'\n[训练前测试] 输入: {test_src[0].tolist()}')
    print(f'[训练前测试] 输出: {greedy_infer(model, test_src, bos_id=BOS_ID, eos_id=EOS_ID)}\n')

    # -------------------------- 步骤6:核心训练循环 -----------------------------
    for step in range(1,total_steps + 1):
        model.train()  # 切换回训练模式 (开启 Dropout)
        src_ids,tgt_ids = generate_reverse_batch(
            batch_size=64,min_len=4,max_len=10,vocab_size=VOCAB_SIZE,
            pad_id=PAD_ID,bos_id=BOS_ID,eos_id=EOS_ID
        )
        src_ids,tgt_ids = src_ids.to(device),tgt_ids.to(device)

        # Teacher Forcing 右移错位切分
        # tgt_in: [<BOS>,  w1,  w2,  ...,  wn ]  (去掉最后 1 位，喂给 Decoder)
        # tgt_y:  [  w1,   w2,  w3,  ..., <EOS>] (去掉开头 <BOS>，作为标准答案)
        tgt_in = tgt_ids[:,:-1]
        tgt_y = tgt_ids[:,1:]

        # 1. 清空上一步残留梯度
        optimizer.zero_grad()

        # 2.端到端并行前向传播，输出(B,L_tgt-1,vocab_size)原始打分
        logits = model(src_ids,tgt_in)

        # 3.展平为 (B * S,V) 和 (B * S) 后计算 Loss，自动跳过 <PAD> 位置
        loss = criterion(logits.reshape(-1,VOCAB_SIZE),tgt_y.reshape(-1))

        # 4.反向传播计算梯度
        loss.backward()

        # 5.梯度裁剪:把所有参数总梯度 L2 范数限制在 1.0 以内，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(),max_norm=1.0)

        # 6.更新权重,并把学习率调度器往前推一步
        optimizer.step()
        scheduler.step()

        if step % 50 ==0 or step == 1 :
            # 取出当前的学习率
            cur_lr = optimizer.param_groups[0]['lr']
            print(f'Step {step:3d}/{total_steps} | Loss: {loss.item():.4f} | LR: {cur_lr:.6f}')

    # ------------------------- 步骤7:训练后验收测试 ----------------------------
    print('\n[训练后验收] 测试 3 条全新序列:')
    test_cases = [
        [11, 22, 33, 44, 19],
        [7, 8, 9, 10, 25, 36, 42],
        [49, 3, 18, 27]
    ]

    for case in test_cases : 
        src_tensor = torch.tensor([case],dtype=torch.long,device=device)
        pred = greedy_infer(model,src_tensor,bos_id=BOS_ID,eos_id=EOS_ID)
        expected = [BOS_ID] + case[::-1] + [EOS_ID]
        status = '✅ 完美' if pred == expected else '❌ 偏差'
        print(f'  输入: {case} -> 预测: {pred} | 期望: {expected} {status}')