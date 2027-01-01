"""A second program for the cases: a small image model with a recurrent part."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Residual(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(h + x)


class Net(nn.Module):
    def __init__(self, channels=12, hidden=24, classes=5):
        super().__init__()
        self.stem = nn.Conv2d(3, channels, 3, padding=1)
        self.stage = nn.Sequential(Residual(channels), Residual(channels))
        self.pool = nn.MaxPool2d(2)
        self.rnn = nn.GRU(channels * 6, hidden, batch_first=True)
        self.head = nn.Linear(hidden, classes)

    def forward(self, images):
        x = self.stem(images)
        x = self.stage(x)
        x = self.pool(x)
        x = x.permute(0, 2, 1, 3).flatten(2)
        states, _ = self.rnn(x)
        summary = states.mean(dim=1)
        return self.head(summary)


def batches(count, size):
    rng = np.random.default_rng(3)
    for _ in range(count):
        images = rng.normal(size=(size, 12, 12, 3)).astype("float32")
        labels = rng.integers(0, 5, size=size)
        images = (images - 0.1) / 0.9
        images = torch.from_numpy(images).permute(0, 3, 1, 2)
        yield images, torch.from_numpy(labels)


def main():
    torch.manual_seed(7)
    np.random.seed(7)
    model = Net()
    average = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, nesterov=True)
    for images, labels in batches(5, 8):
        flip = torch.rand(images.size(0)) < 0.5
        images = torch.where(flip[:, None, None, None], images.flip(-1), images)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        penalty = sum(p.pow(2).sum() for p in model.parameters())
        total = loss + 1e-3 * penalty
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        with torch.no_grad():
            for name, value in model.state_dict().items():
                if value.is_floating_point():
                    average[name].mul_(0.9).add_(value, alpha=0.1)
        print(f"{loss.item():.6f}")
    model.eval()
    with torch.no_grad():
        images, labels = next(batches(1, 16))
        print((model(images).argmax(1) == labels).float().mean().item())


if __name__ == "__main__":
    main()
