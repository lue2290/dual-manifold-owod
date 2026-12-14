import math, time
import torch
from torch import nn
from torch.nn import functional as F


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(1024, 512), nn.GELU(), nn.Linear(512, 256))
        self.skip = nn.Linear(1024, 256, bias=False)

    def forward(self, x):
        return F.normalize(self.skip(x) + self.body(x), dim=-1)


def supcon(z, labels):
    logits = z @ z.T / 0.07
    eye = torch.eye(len(z), device=z.device, dtype=torch.bool)
    pos = (labels[:, None] == labels[None]) & ~eye
    logits = logits.masked_fill(eye, -torch.inf)
    prob = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    return -(torch.where(pos, prob, 0).sum(-1) / pos.sum(-1)).mean()


def train(bank, labels):
    assert bank.device.type == labels.device.type == "cpu"
    torch.manual_seed(0)
    head = Adapter()
    classifier = nn.Parameter(torch.randn(int(labels.max()) + 1, 256) * 0.01)
    optimizer = torch.optim.AdamW(
        list(head.parameters()) + [classifier], lr=0.001, weight_decay=0.01
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, 40)
    losses = []
    start = time.time()
    for epoch in range(40):
        total = 0.0
        order = torch.randperm(len(labels))
        for ids in order.split(64):
            aug = torch.randint(1, 3, (len(ids),))
            x = torch.cat([bank[ids, 0], bank[ids, aug]], 0)
            y = labels[ids].repeat(2)
            z = head(x)
            cos = z @ F.normalize(classifier, dim=-1).T
            margin = F.one_hot(y, len(classifier)) * 0.2
            loss = F.cross_entropy((cos - margin) / 0.07, y) + 0.1 * supcon(z, y)
            assert torch.isfinite(loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach())
        schedule.step()
        losses.append(total / math.ceil(len(labels) / 64))
    head.eval()
    for p in head.parameters():
        p.requires_grad_(False)
    return head, dict(
        seconds=time.time() - start,
        epochs=40,
        losses=losses,
        fit_rows=len(labels),
        seed=0,
    )
