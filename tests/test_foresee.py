"""預判對手的實驗程式：不能偷看現況；手不歪、對手就是自己時，要真的猜得中。"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.foresee import Foresee  # noqa: E402
from src.game import NP, VMAX, Game, rotations  # noqa: E402
from src.match import NetAgent  # noqa: E402
from src.net import Policy, rot_to_world  # noqa: E402
from src.view import DIM, SELF, look  # noqa: E402

W = 24


@pytest.fixture(scope="module")
def table():
    """隨便一個網路（沒練過，但輸出放大，會到處亂動）自己打自己 4 秒"""
    torch.manual_seed(3)
    pi = Policy("grid", 64)
    with torch.no_grad():
        pi.net.head.weight.mul_(300)
    a = NetAgent(dict(kind="grid", width=64, pi=pi.state_dict()), temp=0.0, device="cpu")
    g = Game([0] * W, "cpu", 3)
    g.nk.fill_(0.0), g.vm.fill_(VMAX), g.dly.fill_(6)
    g.dly[:, 0] = 16
    g.reset(0.0)
    f, v, rot = Foresee(a, nk_b=0.0), torch.zeros(W, NP, DIM), rotations(g.mode)
    w, k = torch.arange(W), torch.zeros(W, dtype=torch.long)
    for _ in range(60):
        look(g, v)
        c = torch.zeros(W, NP, 2)
        c[:, 0], c[:, 1] = f(g, w, k), a(v[:, 1])
        g.cmd.copy_(rot_to_world(c, rot))
        g.advance()
    return g, f, w, k


def test_guess_is_right_when_the_opponent_is_me(table):
    g, f, w, k = table
    f(g, w, k)
    v = look(g, torch.zeros(W, NP, DIM))
    plain = (v[:, 0, SELF + 4:SELF + 6] - g.mp[:, 1]).norm(dim=-1).mean()       # 假設維持原速
    guess = (f.h.mp[:, 1] - g.mp[:, 1]).norm(dim=-1).mean()
    assert (f.h.mp[:, 0] - g.mp[:, 0]).abs().max() < 1e-3                       # 自己的手不歪，位置要完全一樣
    assert guess < 0.05 and guess < plain * 0.5


def test_never_peeks(table):
    g, f, w, k = table
    f(g, w, k)
    before = [f.v.clone(), f.h.mp.clone(), f.h.bp.clone()]
    keep = {n: t.clone() for n, t in g.x.items()}
    for n in ("bp", "bv", "mp", "mv", "mn"):                                    # 把真正的現況全部弄亂
        g.x[n].add_(0.3)
    g.cmd[:, 1:] += 1.0
    for a in range(16):                                                         # 反應時間以內的畫面、對手的命令也弄亂
        i = (g.fi - a) % len(g.hbp)
        for n in ("hbp", "hbv", "hmp", "hmv"):
            g.x[n][i] += 0.3
    g.hcmd[:, :, 1:] += 1.0                                                     # 對手的命令從頭到尾都不能看
    f(g, w, k)
    for x, y in zip(before, (f.v, f.h.mp, f.h.bp)):
        assert torch.equal(x, y)
    for n, t in keep.items():
        g.x[n].copy_(t)
