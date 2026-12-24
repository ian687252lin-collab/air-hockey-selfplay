"""神經網路：每顆球、每個人各自過同一個小網路，再合起來決定，所以人數和球數可以變。"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.game import NB, VMAX
from src.view import BALL, BALL2, BASE, DIM, ENT, ENT2, SELF

# ---- 動作：24 個方向 × 5 種快慢，加上「停」 ----
DIRS, SPEEDS = 24, (0.12, 0.3, 0.55, 0.8, 1.0)
NACT = 1 + DIRS * len(SPEEDS)
BINS, VLIM = 51, 1.1


def action_table(device):
    a = torch.arange(DIRS, device=device) * (2 * math.pi / DIRS)
    s = torch.tensor(SPEEDS, device=device) * VMAX
    d = torch.stack([a.cos(), a.sin()], -1)
    return torch.cat([torch.zeros(1, 2, device=device), (s[:, None, None] * d).reshape(-1, 2)])


class Net(nn.Module):
    """out = 輸出幾個數字。策略：NACT（選項）或 4（連續動作）；評分：BINS（輸贏分數的分布）"""

    def __init__(self, out, width=256, past=0):
        super().__init__()
        self.past = past                       # 1 = 也看「沒推算過的舊畫面」
        self.ball = nn.Sequential(nn.Linear(BALL + SELF + BALL2 * past, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU())
        self.ent = nn.Sequential(nn.Linear(ENT + SELF + ENT2 * past, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU())
        self.trunk = nn.Sequential(nn.Linear(SELF + 2 * 128 + 2 * 96, width), nn.LayerNorm(width), nn.SiLU(),
                                   nn.Linear(width, width), nn.LayerNorm(width), nn.SiLU())
        self.head = nn.Linear(width, out)
        with torch.no_grad():
            self.head.weight.mul_(0.01)
            self.head.bias.zero_()

    def forward(self, x):
        me = x[..., :SELF]
        e = x[..., SELF:SELF + 3 * ENT].unflatten(-1, (3, ENT))
        b = x[..., SELF + 3 * ENT:BASE].unflatten(-1, (NB, BALL))
        me3 = me[..., None, :].expand(*me.shape[:-1], 3, SELF)
        eb, bb = [e, me3], [b, me3]
        if self.past:
            eb.append(x[..., BASE:BASE + 3 * ENT2].unflatten(-1, (3, ENT2)))
            bb.append(x[..., BASE + 3 * ENT2:].unflatten(-1, (NB, BALL2)))
        b = self.ball(torch.cat(bb, -1)) * b[..., :1]            # 不在場上的球不算
        e = self.ent(torch.cat(eb, -1))
        z = torch.cat([me, b.amax(-2), b.sum(-2), e.amax(-2), e.mean(-2)], -1)
        return self.head(self.trunk(z))


class Policy(nn.Module):
    """輸入看到的畫面，輸出動作。kind = 'grid'（選項）或 'cont'（連續數字）"""

    def __init__(self, kind="grid", width=256, past=0):
        super().__init__()
        self.kind, self.net = kind, Net(NACT if kind == "grid" else 4, width, past)
        self.register_buffer("table", action_table("cpu"), persistent=False)

    def forward(self, x):
        return self.net(x)

    def raw(self, d):
        return d.logits if self.kind == "grid" else torch.cat([d.loc, d.scale.log() + 0.7], -1)

    def pick(self, o):
        """從網路輸出直接抽一個動作（比內建的抽樣快）"""
        o = o.float()
        if self.kind == "grid":
            return (o - torch.empty_like(o).exponential_().log()).argmax(-1)
        return o[..., :2] + torch.randn_like(o[..., :2]) * (o[..., 2:].clamp(-3, 1) - 0.7).exp()

    def dist(self, x):
        o = self.net(x).float()
        if self.kind == "grid":
            return torch.distributions.Categorical(logits=o, validate_args=False)
        return torch.distributions.Normal(o[..., :2], (o[..., 2:].clamp(-3, 1) - 0.7).exp(), validate_args=False)

    def logp(self, d, a):
        return d.log_prob(a) if self.kind == "grid" else d.log_prob(a).sum(-1)

    def entropy(self, d):
        return d.entropy() if self.kind == "grid" else d.entropy().sum(-1)

    def command(self, a):
        """動作 -> 自己視角的速度命令"""
        if self.kind == "grid":
            return self.table[a]
        return a * VMAX / a.norm(dim=-1, keepdim=True).clamp(min=1.0)

    def act(self, x, sample=True):
        d = self.dist(x)
        a = d.sample() if sample else (d.probs.argmax(-1) if self.kind == "grid" else d.mean)
        return a, d


class ValueDist:
    """輸贏分數切成 51 格的分布（把目標抹開一點，比直接猜一個數字穩）"""

    def __init__(self, device):
        self.edges = torch.linspace(-VLIM, VLIM, BINS + 1, device=device)
        self.mid = (self.edges[1:] + self.edges[:-1]) / 2
        self.sig = 0.75 * (self.edges[1] - self.edges[0]) * math.sqrt(2)

    def mean(self, logits):
        return (logits.float().softmax(-1) * self.mid).sum(-1)

    def loss(self, logits, target):
        c = torch.erf((self.edges - target.clamp(-1, 1)[:, None]) / self.sig)
        p = (c[:, 1:] - c[:, :-1]) / (c[:, -1:] - c[:, :1])
        return -(p * F.log_softmax(logits.float(), -1)).sum(-1)


def rot_to_world(v, r):
    """自己視角 -> 桌子方向；r = 座位的方向編號"""
    x, y = v[..., 0], v[..., 1]
    c = torch.tensor([1., 0., -1., 0.], device=v.device)[r]
    s = torch.tensor([0., 1., 0., -1.], device=v.device)[r]
    return torch.stack([c * x - s * y, s * x + c * y], -1)


def grow(sd):
    """把「不看舊畫面」的網路改成「會看」：多出來的輸入先接 0，所以一開始打法完全一樣，之後可以接著練"""
    out = dict(sd)
    for k, v in sd.items():
        for part, n in (("ball.0.weight", BALL2), ("ent.0.weight", ENT2)):
            if k.endswith(part):
                out[k] = torch.cat([v, torch.zeros(len(v), n, dtype=v.dtype, device=v.device)], 1)
    return out


def count(m):
    return sum(p.numel() for p in m.parameters())


assert DIM == BASE + 3 * ENT2 + NB * BALL2
