"""A small language model and training loop that the cases change one line of."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Attention(nn.Module):
    def __init__(self, dim, heads, context):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.register_buffer("mask", torch.tril(torch.ones(context, context)))

    def forward(self, x):
        batch, time, dim = x.shape
        q, k, v = self.qkv(x).split(dim, dim=2)
        k = k.view(batch, time, self.heads, dim // self.heads).transpose(1, 2)
        q = q.view(batch, time, self.heads, dim // self.heads).transpose(1, 2)
        v = v.view(batch, time, self.heads, dim // self.heads).transpose(1, 2)
        scores = q @ k.transpose(-2, -1)
        scores = scores * (1.0 / math.sqrt(k.size(-1)))
        scores = scores.masked_fill(self.mask[:time, :time] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        y = weights @ v
        y = y.transpose(1, 2).contiguous().view(batch, time, dim)
        return self.out(y)


class Block(nn.Module):
    def __init__(self, dim, heads, context, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads, context)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.ln1(x)))
        x = x + self.drop(self.mlp(self.ln2(x)))
        return x


class Model(nn.Module):
    def __init__(self, vocab=61, dim=48, heads=4, layers=2, context=32, dropout=0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab, dim)
        self.pos = nn.Embedding(context, dim)
        self.blocks = nn.ModuleList(
            Block(dim, heads, context, dropout) for _ in range(layers)
        )
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, tokens, targets):
        positions = torch.arange(tokens.size(1))
        x = self.tok(tokens) + self.pos(positions)
        for block in self.blocks:
            x = block(x)
        logits = self.head(self.ln(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return loss


def main():
    torch.manual_seed(1)
    data = torch.randint(0, 61, (4000,))
    model = Model()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.1)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.9**step)
    for _ in range(4):
        optimizer.zero_grad()
        for _ in range(2):
            starts = torch.randint(0, 3900, (8,))
            tokens = torch.stack([data[s : s + 32] for s in starts])
            targets = torch.stack([data[s + 1 : s + 33] for s in starts])
            loss = model(tokens, targets) / 2
            loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        print(f"{loss.item():.6f}")


if __name__ == "__main__":
    main()
