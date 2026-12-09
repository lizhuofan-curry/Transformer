import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer_course.transformer import Transformer

# ===================== 策略1:Greedy Search(贪心搜索)-每一步选概率最大的词 ===============
# Python的装饰器，相当于把整个函数都包进了with torch.no_grad():
# 和 model.eval() 分工不同：model.eval() 负责关掉 Dropout；@torch.no_grad() 负责关闭梯度记录
@torch.no_grad()
def greedy_decode(
    model:Transformer,
    src_ids:torch.Tensor,
    max_len:int = 30,
    bos_id:int = 1,
    eos_id:int = 2
):
    '''
    贪心解码:每一步直接选出最后一个位置得分最高的词,拼接到序列末尾继续生成
    Args:
        model: 训练好的完整的Transformer 模型
        src_ids: 源序列 Token ID,形状为 (B,L_src)
        max_len: 允许生成的最大总长度(包含开头的<BOS>)
        bos_id:  起始符 <BOS> 的 Token ID
        eos_id:  结束符 <EOS> 的 Token ID
    Returns:
        tgt_ids:自回归生成的目标序列,形状为 (B,L_gen)
    '''
    # 切换到推理模式，关闭 Dropout，保证生成结果稳定可复现
    model.eval()
    B = src_ids.size(0)
    device = src_ids.device

    # ------------------- 步骤1:编码源序列(整场推理只算一次) --------------
    # 源序列从头到尾固定不变，提前算好语义记忆 enc_output 和源句掩码 src_mask 供后面反复使用
    src_mask = model.make_src_mask(src_ids) # (B,1,1,L_src)
    enc_output = model.encode(src_ids)

    # ------------------ 步骤2:初始化目标输入为<BOS> ---------------------
    # 推理时刚开始手里一个目标词都没有，先放一个起始信号 <BOS> 启动解码器
    tgt_ids = torch.full((B,1),bos_id,dtype=torch.long,device=device) # (B,1)
    finished = torch.zeros(B,dtype=torch.bool,device=device)  # 记录每条样本是否已遇到 <EOS>

    # ------------------ 步骤3:自回归串行生成循环 ------------------------
    for _ in range(max_len - 1):
        # 1.送入解码器 + 输出投影层，得到当前所有位置对词表的原始打分
        # logits 形状 :(B,L_cur,tgt_vocab_size)
        logits = model.decode(tgt_ids,enc_output,src_mask=src_mask)

        # 2.只取最末尾位置 (-1)的打分，因为只有它是在预测"下一个还没出生的新词"
        # 形状变化: (B,L_cur,tgt_vocab_size) -> (B,tgt_vocab_size)
        next_token_logits = logits[:,-1,:]

        # 3.选出分数最高的词 (因为Softmax 单调保序,直接 argmax 等价于先 softmax 在argmax)
        # argmax()拿的是最大值所在的下标位置(也就是词表里的 Token ID)
        next_token = next_token_logits.argmax(dim=-1,keepdim=True) # (B,1)

        # 4.将新词拼到已生成序列的末尾,作为下一步的新输入
        tgt_ids = torch.cat([tgt_ids,next_token],dim=1) # (B,L_cur + 1)

        # 5.若这个 batch 里所有样本都生成过 <EOS>,提前结束循环
        finished = finished | (next_token.squeeze(-1) == eos_id)
        if finished.all():
            break

    return tgt_ids

# ================== 策略2: Beam Search (束搜索) -- 保留 k 条全局最优路径 + 长度归一化 ================
@torch.no_grad()
def beam_search_decode(
    model:Transformer,
    src_ids:torch.Tensor,
    max_len:int = 30,
    bos_id:int = 1,
    eos_id:int = 2,
    beam_size:int = 4,
    length_penalty_alpha:float = 0.6
)-> torch.Tensor:
    '''
    束搜索解码(单样本版 B=1):每一步同时积累对数概率最高的 beam_size 条候选路径
    Args:
        src_ids:        单条源序列 Token ID,形状为(1,L_src)
        beam_size:      束宽 k (同时探索的候选路径数量)
        length_penalty_alpha:长度归一化系数 α (常用 0.6~0.7,防止模型为了少加负数提前结束)
    Returns:
        best_seq:       归一化得分最高的生成序列,形状为 (1,L_best)
    '''
    assert src_ids.size(0) == 1, '教学版 Beam Search 一次只处理单条样本(B=1)'
    model.eval()
    device = src_ids.device

    # ----------------- 步骤1:编码源序列并复制 beam_size 份 ----------------
    src_mask = model.make_src_mask(src_ids)     # (1,1,1,L_src)
    enc_output = model.encode(src_ids)          # (1,L_src,d_model)

    # 将源句记忆复制 k 份，让 k 条候选路径正好组成一个 batch 并行通过解码器
    enc_output = enc_output.repeat(beam_size,1,1)   # (k,L_src,d_model)
    src_mask = src_mask.repeat(beam_size,1,1,1)     # (k,1,1,L_src)

    # ------------------ 步骤2:初始化 k 条路径与积累得分 ---------------------
    beams = torch.full((beam_size,1),bos_id,dtype=torch.long,device=device) # (k,1)
    # 技巧:第0步时 k条起点全部都是 <BOS>,把第 1～k-1条初始分设为 -inf
    # 强迫第 1 步只从第 0 条路径展开，选出 Top-k个不同的第一个词
    beam_scores = torch.full((beam_size,),float('-inf'),device=device)
    beam_scores[0] = 0.0

    finished_beams = [] # 存放已经生成 <EOS> 的完整候选序列及其归一化得分

    # ------------------ 步骤3:逐步拓展路径并筛选全局 Top-k --------------------
    for _ in range(max_len - 1):
        logits = model.decode(beams,enc_output,src_mask=src_mask) # (k,L_cur,vocab_size)
        vocab_size = logits.size(-1)

        # 取最后一个位置做 log_softmax,把概率连乘转换为对数概率相加(全部为负数)
        log_probs = F.log_softmax(logits[:,-1,:],dim=-1) # (k,vocab_size)

        # 每条旧路的累积得分 + 下一步每个词的对数概率 -> 得到 (k,vocab_size) 总分表
        total_scores = beam_scores.unsqueeze(1) + log_probs

        # 展成一维后一次性选出全局分数最高的 beam_size 组合
        top_scores,top_indices = torch.topk(total_scores.view(-1),k = beam_size)

        # 反推每个获胜组合分别来自“哪一条路径(beam_idx)”和“选了哪个新词(token_idx)”
        beam_idx = top_indices // vocab_size
        token_idx = top_indices % vocab_size

        next_beams =[]
        next_scores = []

        for idx in range(beam_size):
            b_i = beam_idx[idx].item()
            t_i = token_idx[idx].item()
            score = top_scores[idx].item()
            seq = torch.cat([beams[b_i],torch.tensor([t_i],device=device)])

            if t_i == eos_id:
            # 遇到 <EOS> 说明这条路已写完，用 score/(长度 ** α)做长度公平归一化
                norm_score = (seq.size(0) ** length_penalty_alpha)
                finished_beams.append((norm_score,seq))
            else:
                next_beams.append(seq)
                next_scores.append(score)

        # 若所有候选都已经生成 <EOS>,提前结束搜索
        if len(next_beams) == 0:
            break

        # 更新活跃路径:若部分路径已结束导致活跃数减少，同步缩减编码器记忆的 batch 维度
        beams = torch.stack(next_beams,dim=0)
        beam_scores=torch.tensor(next_scores,device=device)
        if beams.size(0) != enc_output.size(0):
            cur_k = beams.size(0)
            enc_output = enc_output[:cur_k]
            src_mask = src_mask[:cur_k]
            beam_size= cur_k

    # ------------------ 步骤4:返回最终得分最高的序列 -----------------
    if finished_beams:
        # 正常情况:至少有一条路生成了<EOS>
        # 按每个元组的第0项来排序，让分数最大的排左边第0位
        finished_beams.sort(key = lambda x:x[0],reverse=True)
        # 取出第一名里面的句子张量，再最前面补回 Batch 维度
        # 因为 finished_beams[0] 拿到的是一个“打包了 2 样东西的元组”(分数，句子张量)
        return finished_beams[0][1].unsqueeze(0)
    # 这是兜底情况，跑慢也没遇到过<EOS>
    best_idx = beam_scores.argmax().item()
    return beams[best_idx].unsqueeze(0)
    
# ==================== 策略3:Temperature + Top-p(Nucleus)Sampling 核采样 =================
def top_p_sampling(
        logits:torch.tensor,
        p:float = 0.9,
        temperature:float = 1.0
)-> torch.tensor:
    '''
    单步核采样:用 Temperature 调节随机性,再只保留累积概率达标的核心候选词抽签
    Args:
        logits:  最后一个位置的原始打分,形状为(B,vocab_size)
        p:       累计概率阈值(常用 0.9～0.95)
        temperature:温度系数(T<1 更保守确定,T>1更随机发散,T=1 不缩放)
    Returns:
        next_token:按概率抽签选出的下一个词 ID,形状为 (B,1)
    '''
    # 1.温度缩放:除以 T 改变原始分数差距大小
    scale_logits = logits / max(temperature,1e-6)

    # 2.从高到低排序并计算累计概率
    # descending=True 表示降序（从大到小）
    # sorted_logits（排好序的分数）,sorted_indices（它们原本的词表编号）
    sorted_logits,sorted_indices = torch.sort(scale_logits,descending=True,dim=-1)
    sorted_probs = F.softmax(sorted_logits,dim=-1)
    # 从左到右一格一格把前面的概率加起来
    cumulative_probs = torch.cumsum(sorted_probs,dim=-1) 

    # 3.标记出“累计概率超过 p”的尾部低概率词
    sorted_indices_to_remove = cumulative_probs > p

    # 关键保底:把标记整体右移一位，并把第0位强制设为 False
    # 这样就算第 0 个词自己的概率就超过p,也能至少保留它自己，不会全员被清空
    # 本质上实现右移
    sorted_indices_to_remove[:,1:]=sorted_indices_to_remove[:,:-1].clone()
    sorted_indices_to_remove[:,0] = False

    # 4.用 scatter 把“排序顺序的淘汰标记”放回原本的词表编号位置
    indices_to_remove = sorted_indices_to_remove.scatter(dim=-1,index=sorted_indices,src = sorted_indices_to_remove)

    # 5.被淘汰的词置为 -inf (Softmax 后概率变 0),剩余核心词重新归一化后按概率摸球抽签
    filtered_logits = scale_logits.masked_fill(indices_to_remove,float('-inf'))
    probs = F.softmax(filtered_logits,dim=-1)
    # PyTorch 里的按概率随机采样函数
    next_token = torch.multinomial(probs,num_samples=1) # (B,1)
    return next_token

@torch.no_grad()
def sample_decode(
    model:Transformer,
    src_ids:torch.Tensor,
    max_len:int = 30,
    bos_id:int = 1,
    eos_id:int = 2,
    p:float = 0.9,
    temperature:float = 0.8
)->torch.Tensor:
    '''
    结合 Temperature + Top-p 核采样的完整自回归生成循环
    '''
    model.eval()
    B = src_ids.size(0)
    device = src_ids.device

    src_mask = model.make_src_mask(src_ids)
    enc_output = model.encode(src_ids)
    tgt_ids = torch.full((B,1),bos_id,dtype=torch.long,device=device)
    finished = torch.zeros(B,dtype=torch.bool,device=device)

    for _ in range(max_len - 1):
        logits = model.decode(tgt_ids,enc_output,src_mask=src_mask)
        next_token = top_p_sampling(logits[:,-1,:,],p=p)
        tgt_ids = torch.cat([tgt_ids,next_token],dim=1)

        finished = finished | (next_token.squeeze(-1) == eos_id)
        if finished.all():
            break
    return tgt_ids

# ========= 推理显存优化:Grouped-Query Attention (GQA,分组查询注意力) ===============
class GroupedQueryAttention(nn.Module):
    '''
    分组查询注意力(GQA):现代大模型(如 Llama 3 / Qwen) 压缩 KV Cache 显存的核心技术
    思路:多个相近的 Query 头共享同一组 Key/Value 头，大幅减小 KV 投影参数与推理显存占用
    '''
    def __init__(self,d_model:int,n_q_heads:int,n_kv_heads:int):
        '''
        Args:
            d_model:    模型统一维度 (如 512 或 4096)
            n_q_heads:  Query 注意力头的总数 (如 32)
            n_kv_heads: Kay/Value 组数 (例如 8,等于 n_q_heads时为 MHA,等于1时为MAQ)
        '''
        super().__init__()
        assert d_model % n_q_heads ==0, 'd_model 必须能被 n_q_heads 整除'
        assert n_q_heads % n_kv_heads == 0, 'n_q_heads 必须能被 n_kv_heads 整除'

        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.n_groups = n_q_heads // n_kv_heads  # 每组有几个 Q 头共享 1份 KV
        self.d_k = d_model // n_q_heads # 每个头的维度

        # 投影层:Q 保留全部 n_q_heads,K/V只投影 n_kv_heads 组(直接变瘦，省显存)
        self.W_q = nn.Linear(d_model,n_q_heads * self.d_k,bias = False)
        self.W_k = nn.Linear(d_model,n_kv_heads * self.d_k,bias = False)
        self.W_v = nn.Linear(d_model,n_kv_heads * self.d_k,bias = False)
        self.W_o = nn.Linear(d_model,d_model,bias = False)

    def forward(self,x:torch.Tensor,mask:torch.Tensor=None) -> torch.Tensor:
        '''
        前向传播:投影拆分多头 -> 复制对齐 KV 组 -> 计算缩放点积注意力 -> 合并输出
        Args:
            x:输入特征,维度 (B,L,d_model)
            mask:可选注意力掩码
        Returns:
            output:输出特征,维度 (B,L,d_model)
        '''
        B,L,D = x.shape

        # ---------------- 步骤1:投影 Q/K/V并拆分多头 ---------------
        Q = self.W_q(x).view(B,L,self.n_q_heads,self.d_k).transpose(1,2)
        K = self.W_k(x).view(B,L,self.n_kv_heads,self.d_k).transpose(1,2)
        V = self.W_v(x).view(B,L,self.n_kv_heads,self.d_k).transpose(1,2)

        # --------------- 步骤2: 复制拓展 KV,使头数与 Q 对齐 ------------------
        # 在 dim = 1 (头数维)将每组 KV 连续重复 n_groups 次，例如 [k0, k1] -> [k0, k0, k1, k1]
        if self.n_groups > 1:
            K = K.repeat_interleave(self.n_groups,dim=1) # (B,n_q_heads,L,d_k)
            V = V.repeat_interleave(self.n_groups,dim=1) # (B,n_q_heads,L,d_k)

        # ---------------- 步骤3: 计算缩放点积注意力(与标准 MHA 一致) --------------
        scores = torch.matmul(Q,K.transpose(-1,-2))/math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(~mask.bool(),float('-inf'))
        attn_weights = F.softmax(scores,dim=-1)
        output = torch.matmul(attn_weights,V)

        # ---------------- 步骤4:合并多头并输出投影 -------------------
        output = output.transpose(1,2).contiguous().view(B,L,D)
        return self.W_o(output)

# 测试代码 (验证 3 种解码策略与 GQA 维度及参数压缩效果)
if __name__ == '__main__':
    torch.manual_seed(42)
    # 1. 实例化一个小号完整 Transformer 验证生成流程
    model = Transformer(
        src_vocab_size=1000,
        tgt_vocab_size=1000,
        d_model=128,
        num_heads=4,
        d_ff=512,
        num_encoder_layers=2,
        num_decoder_layers=2,
        max_len=200,
        dropout=0.1,
        pad_token_id=0,
        tie_weights=True
    )
    # 模拟 1 条源序列 (B=1, L_src=8)
    src_ids = torch.randint(3, 1000, (1, 8))

     # 2. 分别跑通三种解码策略 (未训练模型输出随机 ID，主要验证链路和维度)
    greedy_out = greedy_decode(model, src_ids, max_len=12, bos_id=1, eos_id=2)
    beam_out = beam_search_decode(model, src_ids, max_len=12, bos_id=1, eos_id=2, beam_size=4)
    top_p_out = sample_decode(model, src_ids, max_len=12, bos_id=1, eos_id=2, p=0.9, temperature=0.8)
    
    print(f'Greedy Search 输出形状: {greedy_out.shape}, 序列: {greedy_out[0].tolist()}')
    print(f'Beam Search   输出形状: {beam_out.shape}, 序列: {beam_out[0].tolist()}')
    print(f'Top-p 核采样  输出形状: {top_p_out.shape}, 序列: {top_p_out[0].tolist()}')

    # 3. 验证 GQA (模拟 Llama 3 8B 比例：32 个 Q 头分成 8 组 KV)
    gqa = GroupedQueryAttention(d_model=512, n_q_heads=32, n_kv_heads=8)
    x = torch.randn(2, 16, 512)
    gqa_out = gqa(x)
    print(f'GQA 输入形状: {x.shape} -> 输出形状: {gqa_out.shape}')
    print(f'GQA KV 缓存相比标准 MHA 缩减比例: {gqa.n_kv_heads}/{gqa.n_q_heads} = {gqa.n_kv_heads / gqa.n_q_heads:.0%}')

