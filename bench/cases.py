"""The cases. Each one edits bench/base.py by replacing text.

BUGS change the numbers. ``blame`` is text on the line that is to blame, in
either version of the file. HARMLESS edits are rewrites that should be reported
as matching. RANDOM cases are one file run twice.
"""

BUGS = [
    # name, old text, new text, blame
    ("mask off by one", "torch.tril(torch.ones(context, context))",
     "torch.tril(torch.ones(context, context), 1)", "self.register_buffer"),
    ("attention not scaled", "scores = scores * (1.0 / math.sqrt(k.size(-1)))",
     "pass", "scores = scores * (1.0"),
    ("wrong scale", "1.0 / math.sqrt(k.size(-1))", "1.0 / math.sqrt(dim)",
     "scores = scores * (1.0"),
    ("heads reshaped, not transposed",
     "q = q.view(batch, time, self.heads, dim // self.heads).transpose(1, 2)",
     "q = q.reshape(batch, self.heads, time, dim // self.heads)",
     ["scores = q @ k", "q = q."]),
    ("output not transposed back", "y = y.transpose(1, 2).contiguous().view(batch, time, dim)",
     "y = y.reshape(batch, time, dim)",
     ["y = y.", "return self.out(y)"]),
    ("softmax over the wrong axis", "F.softmax(scores, dim=-1)", "F.softmax(scores, dim=-2)",
     "weights = F.softmax"),
    ("keys and values swapped", "q, k, v = self.qkv", "q, v, k = self.qkv",
     ["scores = q @ k", "self.qkv(x).split"]),
    ("approximate GELU", "nn.GELU()", 'nn.GELU(approximate="tanh")', ["x = x + self.drop(self.mlp"]),
    ("norm after the layer", "self.attn(self.ln1(x))", "self.ln1(self.attn(x))",
     ["self.attn(self.ln1(x))", "self.ln1(self.attn(x))", "self.qkv(x).split"]),
    ("missing residual", "x = x + self.drop(self.mlp(self.ln2(x)))",
     "x = self.drop(self.mlp(self.ln2(x)))", "self.drop(self.mlp"),
    ("positions start at one", "torch.arange(tokens.size(1))",
     "torch.arange(1, tokens.size(1) + 1).clamp(max=31)", "positions = torch.arange"),
    ("loss summed per batch", "targets.view(-1))\n        return loss",
     "targets.view(-1), reduction=\"sum\") / tokens.size(0)\n        return loss",
     "loss = F.cross_entropy"),
    ("label smoothing left on", "targets.view(-1))\n        return loss",
     "targets.view(-1), label_smoothing=0.1)\n        return loss", "loss = F.cross_entropy"),
    ("accumulated loss not divided", "loss = model(tokens, targets) / 2",
     "loss = model(tokens, targets)", ["loss = model(tokens, targets)"]),
    ("gradients never cleared", "optimizer.zero_grad()", "pass",
     ["loss.backward()", "optimizer.zero_grad()", "F.cross_entropy"]),
    ("other clipping limit", "model.parameters(), 1.0)", "model.parameters(), 0.1)",
     "clip_grad_norm_"),
    ("Adam instead of AdamW", "torch.optim.AdamW(", "torch.optim.Adam(", "optimizer.step()"),
    ("other learning rate", "lr=3e-3", "lr=3.1e-3", "optimizer.step()"),
    ("schedule never stepped", "schedule.step()", "pass", "optimizer.step()"),
    ("targets not shifted", "data[s + 1 : s + 33]", "data[s : s + 32]",
     "targets = torch.stack"),
    ("one more random draw", "positions = torch.arange(tokens.size(1))",
     "torch.rand(1); positions = torch.arange(tokens.size(1))",
     ["torch.rand(1)", "starts = torch.randint", "self.drop("]),
    ("half precision", "logits = self.head(self.ln(x))",
     "logits = self.head(self.ln(x)).bfloat16().float()", "logits = self.head"),
    ("bigger epsilon", "self.ln = nn.LayerNorm(dim)", "self.ln = nn.LayerNorm(dim, eps=1e-3)",
     "logits = self.head(self.ln(x))"),
    ("dropout in one place only", "x = x + self.drop(self.attn(self.ln1(x)))",
     "x = x + self.attn(self.ln1(x))", "self.attn(self.ln1(x))"),
]  # fmt: skip

HARMLESS = [
    ("built-in attention",
     '''        scores = q @ k.transpose(-2, -1)
        scores = scores * (1.0 / math.sqrt(k.size(-1)))
        scores = scores.masked_fill(self.mask[:time, :time] == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        y = weights @ v
''', "        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)\n"),
    ("scale the queries first",
     '''        scores = q @ k.transpose(-2, -1)
        scores = scores * (1.0 / math.sqrt(k.size(-1)))
''', "        scores = (q * (1.0 / math.sqrt(k.size(-1)))) @ k.transpose(-2, -1)\n"),
    ("reshape for view", "y.transpose(1, 2).contiguous().view(batch, time, dim)",
     "y.transpose(1, 2).reshape(batch, time, dim)"),
    ("einsum for matmul", "y = weights @ v", 'y = torch.einsum("bhts,bhsd->bhtd", weights, v)'),
    ("unused extra work", "weights = F.softmax(scores, dim=-1)",
     "weights = F.softmax(scores, dim=-1); self.entropy = -(weights * (weights + 1e-9).log()).sum(-1)"),
    ("log more", 'print(f"{loss.item():.6f}")',
     'print(f"{loss.item():.6f}", sum(p.norm().item() for p in model.parameters()))'),
    ("mask with where", 'scores.masked_fill(self.mask[:time, :time] == 0, float("-inf"))',
     'torch.where(self.mask[:time, :time] == 0, float("-inf"), scores)'),
    ("loss in two steps", "loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))",
     "loss = F.nll_loss(F.log_softmax(logits.view(-1, logits.size(-1)), -1), targets.view(-1))"),
    ("queries computed after keys",
     '''        k = k.view(batch, time, self.heads, dim // self.heads).transpose(1, 2)
        q = q.view(batch, time, self.heads, dim // self.heads).transpose(1, 2)
''', '''        q = q.view(batch, time, self.heads, dim // self.heads).transpose(1, 2)
        k = k.view(batch, time, self.heads, dim // self.heads).transpose(1, 2)
'''),
    ("residual added in place", "x = x + self.drop(self.attn(self.ln1(x)))",
     "x = self.drop(self.attn(self.ln1(x))).add_(x)"),
    ("batch gathered by index", "torch.stack([data[s : s + 32] for s in starts])",
     "data[starts[:, None] + torch.arange(32)]"),
    ("grouped optimizer", "weight_decay=0.1)", "weight_decay=0.1, foreach=True)"),
]  # fmt: skip

RANDOM = [
    ("data shuffled by unseeded NumPy", "data = torch.randint(0, 61, (4000,))",
     "import numpy; data = torch.from_numpy(numpy.random.permutation(4000) % 61)",
     "numpy.random.permutation"),
    ("seed taken from the clock", "torch.manual_seed(1)", "import time; torch.manual_seed(time.time_ns())",
     "data = torch.randint"),
    ("order of a set of strings", "data = torch.randint(0, 61, (4000,))",
     'words = {f"w{i}" for i in range(4000)}; data = torch.tensor([int(w[1:]) % 61 for w in words])',
     "data = torch.tensor"),
    ("own generator without a seed", "starts = torch.randint(0, 3900, (8,))",
     "g = torch.Generator(); g.seed(); starts = torch.randint(0, 3900, (8,), generator=g)",
     "starts = torch.randint"),
    ("noise added from Python's random", "loss = model(tokens, targets) / 2",
     "import random; loss = model(tokens, targets) * random.uniform(0.49, 0.51)",
     "random.uniform"),
    ("learning rate read from the time", "lr=3e-3", "lr=3e-3 * (1 + __import__('time').time() % 1)",
     "optimizer.step()"),
]  # fmt: skip
