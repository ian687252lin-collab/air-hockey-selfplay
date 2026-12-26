"""球為什麼會停滿 7 秒：量犯規前一刻球在哪、離最近的擊球器多遠、是不是貼牆。

用法：python -m src.stuck runs/名稱/final.pt --mode 0
"""
import argparse

import torch

from src.game import FPD, FPS, HOLD_S, NK, NP, RB, RM, VMAX, Game, half_x, rotations  # noqa: F401
from src.match import DEV, make
from src.net import rot_to_world
from src.view import DIM, look


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("path"), p.add_argument("--mode", type=int, default=0), p.add_argument("--worlds", type=int, default=300)
    p.add_argument("--sec", type=float, default=90)
    q = p.parse_args()
    a, W = make(q.path), q.worlds
    g = Game([q.mode] * W, DEV, 3)
    g.dly.fill_(16), g.nk.fill_(NK), g.vm.fill_(VMAX)
    g.reset(0.0)
    rot, v, cmd = rotations(g.mode), torch.zeros(W, NP, DIM, device=DEV), torch.zeros(W, NP, 2, device=DEV)
    ia, rows, slow, n = g.used.nonzero(as_tuple=True), [], 0.0, 0
    for _ in range(int(q.sec * FPS // FPD)):
        look(g, v)
        cmd[ia] = a(v[ia])
        g.cmd.copy_(rot_to_world(cmd, rot))
        due = (g.hold >= int(HOLD_S * FPS) - 4) & (g.bon == 1) & (g.done == 0)[:, None]
        if due.any():
            w, b = due.nonzero(as_tuple=True)
            pos = g.bp[w, b]
            d = (g.mp[w] - pos[:, None]).norm(dim=-1).amin(1) - RB - RM
            rows.append(torch.cat([pos, g.bv[w, b].norm(dim=-1, keepdim=True), d[:, None]], 1))
        live = (g.bon == 1) & (g.done == 0)[:, None]
        slow += (live & (g.bv.norm(dim=-1) < 0.05)).sum().item()
        n += live.sum().item()
        g.advance()
    print(f"球幾乎不動的時間 {slow / n:.0%}")
    r = torch.cat(rows).cpu()
    hx = 0.5 if q.mode != 2 else 1.0
    side = hx - RB - r[:, 0].abs()
    back = 1 - RB - r[:, 1].abs()
    f = lambda m: f"{m.float().mean():.0%}"
    print(f"滿 7 秒 {len(r)} 次；球速中間值 {r[:, 2].median():.2f}；離最近擊球器的空隙中間值 {r[:, 3].median():.2f} 公尺")
    print(f"貼側牆（2 公分內）{f(side < 0.02)}、貼底牆 {f(back < 0.02)}、離中線 5 公分內 {f(r[:, 1].abs() < 0.05)}、"
          f"還在發球位置附近 {f((r[:, 1].abs() > 0.45) & (r[:, 1].abs() < 0.65) & (r[:, 0].abs() < 0.22) & (r[:, 2] < 0.05))}")
    print("球離自己底線：", [round(x, 2) for x in (1 - r[:, 1].abs()).quantile(torch.tensor([.1, .25, .5, .75, .9])).tolist()])


main()
