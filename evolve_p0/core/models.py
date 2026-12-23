"""Vergleichsmodelle: sagen jeweils das nächste Byte voraus."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def bigram_bits(train, val):
    """Referenz ohne neuronales Netz: Häufigkeit von Byte-Paaren."""
    t = train.long()
    counts = torch.bincount(t[:-1] * 256 + t[1:], minlength=65536).reshape(256, 256).double() + 1
    logp = (counts / counts.sum(1, keepdim=True)).log()
    v = val.long()
    return -logp[v[:-1], v[1:]].mean().item() / math.log(2)


class MLP(nn.Module):
    """Sieht nur die letzten `context` Bytes."""
    def __init__(self, hidden=256, context=8, emb=32):
        super().__init__()
        self.context = context
        self.emb = nn.Embedding(257, emb)  # 256 = Auffüllzeichen
        self.net = nn.Sequential(nn.Linear(context * emb, hidden), nn.GELU(),
                                 nn.Linear(hidden, 256))

    def forward(self, x):
        pad = F.pad(x, (self.context - 1, 0), value=256)
        windows = pad.unfold(1, self.context, 1)
        return self.net(self.emb(windows).flatten(2))


class SparseLinear(nn.Linear):
    """Linear layer with a fixed-size connection mask.

    This first experiment keeps dense tensors and masks their values. It tests
    the learning effect of sparse connectivity, not sparse-kernel speedups.
    """
    def __init__(self, in_features, out_features, density=0.5, dynamic=False):
        super().__init__(in_features, out_features)
        self.density = density
        self.dynamic = dynamic
        mask = torch.zeros_like(self.weight)
        for row in range(out_features):
            count = max(1, round(in_features * density))
            indices = torch.randperm(in_features)[:count]
            mask[row, indices] = 1
        self.register_buffer("mask", mask)

    def forward(self, x):
        return F.linear(x, self.weight * self.mask, self.bias)

    @torch.no_grad()
    def rewire(self, optimizer, fraction=0.1):
        if not self.dynamic:
            return
        for row in range(self.out_features):
            active = torch.where(self.mask[row] != 0)[0]
            inactive = torch.where(self.mask[row] == 0)[0]
            count = min(max(1, round(active.numel() * fraction)), inactive.numel())
            if count == 0:
                continue
            weakest = active[torch.topk(self.weight[row, active].abs(), count,
                                        largest=False).indices]
            self.mask[row, weakest] = 0
            self.weight[row, weakest] = 0
            born = inactive[torch.randperm(inactive.numel(), device=inactive.device)[:count]]
            self.mask[row, born] = 1
            self.weight[row, born] = torch.empty_like(self.weight[row, born]).normal_(0, 0.02)
            # New edges must not inherit momentum from their previous life.
            for state in optimizer.state.get(self.weight, {}).values():
                if torch.is_tensor(state) and state.shape == self.weight.shape:
                    state[row, weakest] = 0
                    state[row, born] = 0


class SparseMLP(nn.Module):
    """MLP baseline with the same dimensions as MLP and masked connections."""
    def __init__(self, hidden=256, context=8, emb=32, density=0.5, dynamic=False):
        super().__init__()
        self.context = context
        self.emb = nn.Embedding(257, emb)
        self.fc1 = SparseLinear(context * emb, hidden, density, dynamic)
        self.fc2 = SparseLinear(hidden, 256, density, dynamic)
        self.dynamic = dynamic

    def forward(self, x):
        pad = F.pad(x, (self.context - 1, 0), value=256)
        windows = pad.unfold(1, self.context, 1)
        h = F.gelu(self.fc1(self.emb(windows).flatten(2)))
        return self.fc2(h)

    @torch.no_grad()
    def rewire(self, optimizer, fraction=0.1):
        self.fc1.rewire(optimizer, fraction)
        self.fc2.rewire(optimizer, fraction)

    def effective_parameters(self):
        dense = sum(p.numel() for p in self.parameters())
        if not hasattr(self, "fc1"):
            return dense
        masked = int(self.fc1.mask.sum().item() + self.fc2.mask.sum().item())
        return dense - self.fc1.weight.numel() - self.fc2.weight.numel() + masked


class FixedSparseMLP(SparseMLP):
    def __init__(self, **kwargs):
        super().__init__(dynamic=False, **kwargs)


class DynamicSparseMLP(SparseMLP):
    def __init__(self, **kwargs):
        super().__init__(dynamic=True, **kwargs)


class GRU(nn.Module):
    """Besitzt einen internen Zustand (einfaches Kurzzeitgedächtnis)."""
    def __init__(self, hidden=256, emb=32):
        super().__init__()
        self.emb = nn.Embedding(256, emb)
        self.rnn = nn.GRU(emb, hidden, batch_first=True)
        self.out = nn.Linear(hidden, 256)

    def forward(self, x):
        h, _ = self.rnn(self.emb(x))
        return self.out(h)
