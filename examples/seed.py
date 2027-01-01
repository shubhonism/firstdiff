import sys

import torch

torch.manual_seed(0)
m = torch.nn.Sequential(
    torch.nn.Linear(8, 16), torch.nn.GELU(), torch.nn.Dropout(0.1), torch.nn.Linear(16, 2)
)
o = torch.optim.AdamW(m.parameters())
d = torch.utils.data.TensorDataset(torch.randn(64, 8), torch.randint(0, 2, (64,)))
for x, y in torch.utils.data.DataLoader(
    d, batch_size=16, shuffle=True, num_workers=0 if len(sys.argv) < 2 else 2
):
    l = torch.nn.functional.cross_entropy(m(x), y)
    o.zero_grad()
    l.backward()
    o.step()
    print(l.item())
