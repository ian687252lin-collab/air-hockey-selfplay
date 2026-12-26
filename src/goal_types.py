"""量 AI 怎麼得分：1 對 1 自己打自己，每一顆進球記下最後一次出手的球速、經過幾次牆、從出手到進門幾秒。

用法：python -m src.goal_types runs/名稱/m105.0.pt --worlds 600
"""
import argparse

import torch

from src.game import FPD, FPS, TIME_LIMIT_S, NP, VMAX, Game, rotations
from src.match import DEV, NetAgent
from src.net import rot_to_world
from src.train import NK
from src.view import DIM, look


@torch.no_grad()
def run(a, worlds, seed=78):
    g = Game([0] * worlds, DEV, seed)
    torch.manual_seed(seed)
    g.dly.fill_(16), g.nk.fill_(NK), g.vm.fill_(VMAX)
    g.reset(0.0)
    rot, v, cmd = rotations(g.mode), torch.zeros(worlds, NP, DIM, device=DEV), torch.zeros(worlds, NP, 2, device=DEV)
    ia = g.used.nonzero(as_tuple=True)
    bank = torch.zeros(worlds, 3, dtype=torch.long, device=DEV)      # 最後一次碰擊球器之後撞了幾次側牆
    shot = torch.zeros(worlds, 3, device=DEV)                        # 出手的球速
    side = torch.zeros(worlds, 3, device=DEV)                        # 最後一次被碰時球在哪半邊
    prev = torch.zeros(worlds, dtype=torch.long, device=DEV)
    speed, banks, secs, defl = [], [], [], []
    for _ in range(int(TIME_LIMIT_S + 1) * FPS // FPD):
        look(g, v)
        cmd[ia] = a(v[ia])
        g.cmd.copy_(rot_to_world(cmd, rot))
        for _ in range(4):
            on, bv, touch, bp = g.bon.clone(), g.bv.clone(), g.touch.clone(), g.bp.clone()
            t = g.t.clone()
            g.advance(1)
            hit = (g.touch != touch) & (g.bon == 1)
            wall = (g.bv[..., 0] * bv[..., 0] < 0) & (bp[..., 0].abs() > 0.4) & ~hit & (on == 1) & (g.bon == 1)
            bank = torch.where(hit, 0, bank + wall)
            shot = torch.where(hit, g.bv.norm(dim=-1), shot)
            side = torch.where(hit, g.bp[..., 1], side)
            gone = (on == 1) & (touch > -1000) & (bp[..., 1].abs() > 0.85) & (g.goals.sum(1) > prev)[:, None] & ((g.bon == 0) | (g.touch < -1000))
            prev = g.goals.sum(1).clone()
            defl.append((side * bp[..., 1] > 0)[gone])
            speed.append(shot[gone]), banks.append(bank[gone]), secs.append(((t[:, None] - touch).float() / 60)[gone])
        if bool((g.done == 1).all()):
            break
    s, b, c, d = map(torch.cat, (speed, banks, secs, defl))
    n, k = len(s), ~d                                                # 分開：守的人碰到了還是進、沒碰到
    s, b, c = s[k], b[k], c[k]
    pc = lambda k: 100 * k.float().mean().item()
    q = lambda k, p: k.quantile(p).item()
    print(f"| {n} 球 | {pc(d):.0f}% | {pc(b == 0):.0f}% | {pc(b == 1):.0f}% | {pc(b >= 2):.0f}% | {q(s, .5):.2f} | {q(s, .9):.2f} | {q(c, .5):.2f} 秒 | {pc(c < 16 / 60):.0f}% |")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path"), p.add_argument("--worlds", type=int, default=600)
    c = p.parse_args()
    print(f"{c.path}，1 對 1 自己打自己 {c.worlds} 場\n")
    print("| 進球數 | 守的人碰到了還是進 | 沒碰到的：直接進 | 反彈一次 | 反彈兩次以上 | 出手球速中間值 | 最快的一成 | 出手到進門（中間值） | 0.267 秒內就進（來不及看到） |\n|---|---|---|---|---|---|---|---|---|")
    run(NetAgent(c.path), c.worlds)
