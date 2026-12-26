"""量防守站位：球在對方半場時，擊球器離自己的球門線多遠、是不是正對球門（1 對 1 自己打自己）。

用法：python -m src.guard_spot runs/名稱/final.pt --worlds 300
"""
import argparse

import torch

from src.game import FPD, FPS, NP, RM, VMAX, Game, rotations
from src.match import DEV, NetAgent
from src.net import rot_to_world
from src.train import NK
from src.view import DIM, look


@torch.no_grad()
def run(a, worlds, seconds=45, seed=79):
    g = Game([0] * worlds, DEV, seed)
    torch.manual_seed(seed)
    g.dly.fill_(16), g.nk.fill_(NK), g.vm.fill_(VMAX)
    g.reset(0.0)
    rot, v, cmd = rotations(g.mode), torch.zeros(worlds, NP, DIM, device=DEV), torch.zeros(worlds, NP, 2, device=DEV)
    ia = g.used.nonzero(as_tuple=True)
    far, off = [], []
    for _ in range(seconds * FPS // FPD):
        look(g, v)
        cmd[ia] = a(v[ia])
        g.cmd.copy_(rot_to_world(cmd, rot))
        g.advance()
        live = (g.done == 0) & (g.bon.sum(1) == 1)
        y = (g.bp[..., 1] * g.bon).sum(1)
        for k, s in ((0, 1), (1, -1)):                        # 座位 0 守下面、座位 1 守上面
            w = live & (y * s > 0.05)
            far.append((g.mp[w, k, 1] * s + 1 - RM))          # 擊球器邊緣離球門線（公尺）
            off.append(g.mp[w, k, 0].abs())
    d, x = torch.cat(far), torch.cat(off)
    q = lambda k, p: 100 * k.quantile(p).item()
    pick = torch.randperm(len(d), device=DEV)[:1_000_000]
    d, x = d[pick], x[pick]
    print(f"擊球器離球門線：中間值 {q(d, .5):.0f} 公分（一半的時間在 {q(d, .25):.0f}～{q(d, .75):.0f}）；"
          f"5 公分內佔 {100 * (d < 0.05).float().mean():.0f}%、20 公分內佔 {100 * (d < 0.2).float().mean():.0f}%；離正中央 {q(x, .5):.0f} 公分")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path"), p.add_argument("--worlds", type=int, default=300)
    c = p.parse_args()
    run(NetAgent(c.path), c.worlds)
