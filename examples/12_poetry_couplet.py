import json
import pathlib
import random
import re
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from torch.utils.data import DataLoader, Dataset

from transformer_course.transformer import Transformer


# ==============================================================================
# 1. 下载并预处理真实《唐诗三百首》数据集 -> 切分成 (上句, 下句) 诗句对
# ==============================================================================
DATA_URL = 'https://raw.githubusercontent.com/xuchunyang/300/master/300.json'
DATA_PATH = pathlib.Path('data/tang300.json')


def load_poetry_pairs() -> list[tuple[str, str]]:
    '''下载(首次)并解析唐诗三百首，提取五言/七言的 (上句, 下句) 配对'''
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists():
        print(f'正在下载《唐诗三百首》数据集到 {DATA_PATH} ...')
        urllib.request.urlretrieve(DATA_URL, DATA_PATH)

    poems = json.loads(DATA_PATH.read_text(encoding='utf-8'))
    pairs = []

    for poem in poems:
        for line in poem['contents'].splitlines():
            # 去掉括号里的注释，按逗号切分上下句，并清理末尾标点
            line = re.sub(r'（.*?）|\(.*?\)', '', line).strip()
            parts = [re.sub(r'[。！？；，、\s]', '', p) for p in re.split(r'[，,]', line)]
            if len(parts) == 2 and 4 <= len(parts[0]) <= 9 and len(parts[0]) == len(parts[1]):
                pairs.append((parts[0], parts[1]))

    return pairs


# ==============================================================================
# 2. 构建字级词表 (CharTokenizer) 与 PyTorch Dataset
# ==============================================================================
class CharVocab:
    '''极简汉字词表：负责“汉字 <-> Token ID”双向转换'''
    def __init__(self, pairs: list[tuple[str, str]]):
        self.pad_id, self.bos_id, self.eos_id, self.unk_id = 0, 1, 2, 3
        self.itos = ['<PAD>', '<BOS>', '<EOS>', '<UNK>']

        chars = sorted({ch for src, tgt in pairs for ch in (src + tgt)})
        self.itos.extend(chars)
        self.stoi = {ch: idx for idx, ch in enumerate(self.itos)}

    def encode(self, text: str, add_special: bool = False) -> list[int]:
        ids = [self.stoi.get(ch, self.unk_id) for ch in text]
        return [self.bos_id] + ids + [self.eos_id] if add_special else ids

    def decode(self, ids: list[int]) -> str:
        skip = {self.pad_id, self.bos_id, self.eos_id}
        return ''.join(self.itos[i] for i in ids if i not in skip)

    def __len__(self) -> int:
        return len(self.itos)


class PoetryDataset(Dataset):
    def __init__(self, pairs: list[tuple[str, str]], vocab: CharVocab):
        self.data = [
            (vocab.encode(src, add_special=False), vocab.encode(tgt, add_special=True))
            for src, tgt in pairs
        ]

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int):
        return self.data[idx]


def collate_fn(batch, pad_id: int = 0):
    '''将一个 batch 内长度不同的诗句在末尾补 <PAD> 对齐成矩形张量'''
    src_seqs, tgt_seqs = zip(*batch)
    max_src = max(len(s) for s in src_seqs)
    max_tgt = max(len(t) for t in tgt_seqs)

    src_pad = [s + [pad_id] * (max_src - len(s)) for s in src_seqs]
    tgt_pad = [t + [pad_id] * (max_tgt - len(t)) for t in tgt_seqs]
    return torch.tensor(src_pad, dtype=torch.long), torch.tensor(tgt_pad, dtype=torch.long)


# ==============================================================================
# 3. 推理生成函数：支持 Greedy（稳妥）与 Top-p 核采样（更有诗意随机性）
# ==============================================================================
@torch.no_grad()
def generate_next_line(
        model: Transformer,
        vocab: CharVocab,
        first_line: str,
        max_len: int = 16,
        use_sample: bool = False,
        temperature: float = 0.8,
        top_p: float = 0.9
) -> str:
    model.eval()
    device = next(model.parameters()).device
    src_ids = torch.tensor([vocab.encode(first_line)], dtype=torch.long, device=device)

    src_mask = model.make_src_mask(src_ids)
    enc_output = model.encode(src_ids)
    tgt_ids = torch.tensor([[vocab.bos_id]], dtype=torch.long, device=device)

    for _ in range(max_len - 1):
        logits = model.decode(tgt_ids, enc_output, src_mask=src_mask)
        next_logits = logits[:, -1, :]

        if not use_sample:
            next_token = next_logits.argmax(dim=-1, keepdim=True)
        else:
            scaled = next_logits / temperature
            sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
            cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
            remove = cum_probs > top_p
            remove[:, 1:] = remove[:, :-1].clone()
            remove[:, 0] = False
            mask = remove.scatter(-1, sorted_idx, remove)
            probs = F.softmax(scaled.masked_fill(mask, float('-inf')), dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

        tgt_ids = torch.cat([tgt_ids, next_token], dim=1)
        if next_token.item() == vocab.eos_id:
            break

    return vocab.decode(tgt_ids[0].tolist())


# ==============================================================================
# 4. 主训练与现场对诗流程
# ==============================================================================
if __name__ == '__main__':
    random.seed(42)
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # --------------------- 步骤1: 准备真实唐诗数据与词表 -----------------------
    pairs = load_poetry_pairs()
    vocab = CharVocab(pairs)
    random.shuffle(pairs)

    split = int(len(pairs) * 0.95)
    train_ds = PoetryDataset(pairs[:split], vocab)
    val_pairs = pairs[split:]
    train_loader = DataLoader(
        train_ds, batch_size=64, shuffle=True,
        collate_fn=lambda b: collate_fn(b, pad_id=vocab.pad_id)
    )
    print(f'真实唐诗对句总数: {len(pairs)} 对 | 汉字词表大小: {len(vocab)} | 运行设备: {device}')

    # --------------------- 步骤2: 实例化完整 Transformer 模型 -----------------
    model = Transformer(
        src_vocab_size=len(vocab),
        tgt_vocab_size=len(vocab),
        d_model=128,
        num_heads=4,
        d_ff=512,
        num_encoder_layers=2,
        num_decoder_layers=2,
        max_len=64,
        dropout=0.1,
        pad_token_id=vocab.pad_id,
        tie_weights=True
    ).to(device)

    # --------------------- 步骤3: 损失函数、AdamW 与学习率调度 ----------------
    epochs = 100
    total_steps = epochs * len(train_loader)
    warmup_steps = int(total_steps * 0.1)
    peak_lr = 2e-3

    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_id, label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=peak_lr, betas=(0.9, 0.98), weight_decay=0.01)
    scheduler = SequentialLR(
        optimizer,
        schedulers=[
            LinearLR(optimizer, start_factor=1e-6 / peak_lr, total_iters=warmup_steps),
            CosineAnnealingLR(optimizer, T_max=total_steps - warmup_steps, eta_min=1e-5),
        ],
        milestones=[warmup_steps]
    )

    # --------------------- 步骤4: 开始训练 ------------------------------------
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for src_ids, tgt_ids in train_loader:
            src_ids, tgt_ids = src_ids.to(device), tgt_ids.to(device)
            tgt_in, tgt_y = tgt_ids[:, :-1], tgt_ids[:, 1:]

            optimizer.zero_grad()
            logits = model(src_ids, tgt_in)
            loss = criterion(logits.reshape(-1, len(vocab)), tgt_y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total_loss += loss.item()

        if epoch % 5 == 0 or epoch == 1:
            avg_loss = total_loss / len(train_loader)
            sample_out = generate_next_line(model, vocab, '床前明月光')
            print(f'Epoch {epoch:2d}/{epochs} | Loss: {avg_loss:.4f} | 试对「床前明月光」→「{sample_out}」')

    # --------------------- 步骤5: 训完验收（经典诗句 + 验证集 + 自创上句） ------
    print('\n=== 经典名句测试 (Greedy) ===')
    for s in ['床前明月光', '春眠不觉晓', '白日依山尽', '两个黄鹂鸣翠柳']:
        print(f'  {s}  →  {generate_next_line(model, vocab, s, use_sample=False)}')

    print('\n=== 没学过的自创/验证集上句 (Top-p 采样对诗) ===')
    custom_lines = ['春风吹绿水', '明月照高楼'] + [p[0] for p in val_pairs[:2]]
    for s in custom_lines:
        print(f'  {s}  →  {generate_next_line(model, vocab, s, use_sample=True, temperature=0.8, top_p=0.9)}')