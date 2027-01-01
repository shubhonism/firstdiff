"""Cases written after firstdiff was finished, to see how it does on new ones.

Same format as cases.py. They edit heldout_base.py.
"""

BUGS = [
    ("no padding in one layer", "self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)",
     'self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False, padding_mode="reflect")',
     "h = self.bn2(self.conv2(h))"),
    ("average pool for max pool", "nn.MaxPool2d(2)", "nn.AvgPool2d(2)", "x = self.pool(x)"),
    ("last state for the mean", "summary = states.mean(dim=1)", "summary = states[:, -1]",
     ["summary = states", "return self.head(summary)"]),
    ("rows and columns swapped", "x.permute(0, 2, 1, 3).flatten(2)", "x.permute(0, 3, 1, 2).flatten(2)",
     ["x = x.permute", "self.rnn(x)"]),
    ("shortcut after the activation", "return F.relu(h + x)", "return F.relu(h) + x",
     "return F.relu(h"),
    ("batch norm momentum", "self.bn2 = nn.BatchNorm2d(channels)",
     "self.bn2 = nn.BatchNorm2d(channels, momentum=0.01)", "h = self.bn2(self.conv2(h))"),
    ("images normalised twice", "images = (images - 0.1) / 0.9",
     "images = (images - 0.1) / 0.9; images = (images - 0.1) / 0.9",
     "images = torch.from_numpy(images)"),
    ("channels read as height", "torch.from_numpy(images).permute(0, 3, 1, 2)",
     "torch.from_numpy(images).reshape(-1, 3, 12, 12)", ["images = torch.from_numpy", "images.flip"]),
    ("flip upside down", "images.flip(-1)", "images.flip(-2)", "images = torch.where"),
    ("flip the other half", "< 0.5", "> 0.5", ["flip = torch.rand", "images = torch.where"]),
    ("no nesterov", ", nesterov=True", "", "optimizer.step()"),
    ("penalty includes only matrices", "for p in model.parameters())\n",
     "for p in model.parameters() if p.ndim > 1)\n", "penalty = sum("),
    ("penalty ten times smaller", "1e-3 * penalty", "1e-4 * penalty", "total = loss +"),
    ("average updated before the step",
     '''        optimizer.step()
        with torch.no_grad():
            for name, value in model.state_dict().items():
                if value.is_floating_point():
                    average[name].mul_(0.9).add_(value, alpha=0.1)
''', '''        with torch.no_grad():
            for name, value in model.state_dict().items():
                if value.is_floating_point():
                    average[name].mul_(0.9).add_(value, alpha=0.1)
        optimizer.step()
''', ["average[name]"]),
    ("left in training mode", "    model.eval()\n", "", ["self.bn1(self.conv1(x))"]),
    ("labels off by one", "yield images, torch.from_numpy(labels)",
     "yield images, torch.from_numpy((labels + 1) % 5)", "torch.from_numpy((labels"),
    ("gradients cleared too late",
     '''        optimizer.zero_grad()
        total.backward()
        optimizer.step()
''', '''        total.backward()
        optimizer.zero_grad()
        optimizer.step()
''', ["optimizer.step()", "self.stem(images)", "optimizer.zero_grad()", "average[name]"]),
    ("one layer frozen", "    model = Net()\n",
     "    model = Net()\n    model.stem.weight.requires_grad_(False)\n",
     ["x = self.stem(images)", "optimizer.step()", "total.backward()"]),
]  # fmt: skip

HARMLESS = [
    ("relu as a clamp", "return F.relu(h + x)", "return (h + x).clamp(min=0)"),
    ("normalised in PyTorch", '''        images = (images - 0.1) / 0.9
        images = torch.from_numpy(images).permute(0, 3, 1, 2)
''', '''        images = torch.from_numpy(images).permute(0, 3, 1, 2)
        images = (images - 0.1) / 0.9
'''),
    ("rearranged before pooling", "x.permute(0, 2, 1, 3).flatten(2)",
     "x.transpose(1, 2).reshape(x.size(0), x.size(2), -1)"),
    ("mean as a sum", "summary = states.mean(dim=1)", "summary = states.sum(dim=1) / states.size(1)"),
    ("penalty from one long vector", "sum(p.pow(2).sum() for p in model.parameters())",
     "torch.cat([p.view(-1) for p in model.parameters()]).pow(2).sum()"),
    ("average with lerp", "average[name].mul_(0.9).add_(value, alpha=0.1)",
     "average[name].lerp_(value, 0.1)"),
    ("extra checks", "        logits = model(images)\n",
     "        logits = model(images)\n        assert torch.isfinite(logits).all()\n"),
    ("accuracy logged during training", '        print(f"{loss.item():.6f}")\n',
     '        print(f"{loss.item():.6f}", (logits.argmax(1) == labels).sum().item())\n'),
    ("flip with indexing", "torch.where(flip[:, None, None, None], images.flip(-1), images)",
     "images.clone().index_put_((flip,), images[flip].flip(-1))"),
]  # fmt: skip

RANDOM = [
    ("loader generator unseeded", "np.random.default_rng(3)", "np.random.default_rng()",
     "torch.from_numpy(images)"),
    ("flip decided by Python", "flip = torch.rand(images.size(0)) < 0.5",
     "import random; flip = torch.tensor([random.random() < 0.5 for _ in range(images.size(0))])",
     "random.random()"),
    ("classes from a set", "yield images, torch.from_numpy(labels)",
     "names = list({'cat', 'dog', 'fox', 'owl', 'yak'}); yield images, torch.tensor([sorted(names).index(names[l]) for l in labels])",
     "sorted(names)"),
]  # fmt: skip
