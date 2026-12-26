"""量遊戲裡實際的球速和手速，拿來跟真實數字比（1 對 1 自己打自己，反應 0.267 秒）。

用法：python -m src.shot_speed runs/名稱/final.pt --worlds 500
「射門」= 球越過中線往對方半場去的那一刻的速度。
"""
import argparse

import torch

from src.game import FPD, FPS, NP, RM, VMAX, VSOFT, Game, rotations
from src.match import DEV, NetAgent
from src.net import rot_to_world
from src.train import NK
from src.view import DIM, look


@torch.no_grad()
def run(a, worlds, seconds=45, seed=81):
    g = Game([0] * worlds, DEV, seed)
    torch.manual_seed(seed)
    g.dly.fill_(16), g.nk.fill_(NK), g.vm.fill_(VMAX)
    g.reset(0.0)
    rot, v, cmd = rotations(g.mode), torch.zeros(worlds, NP, DIM, device=DEV), torch.zeros(worlds, NP, 2, device=DEV)
    ia = g.used.nonzero(as_tuple=True)
    cross, hand, ball, line, sec = [], [], [], 0, 0.0
    y0 = None
    for _ in range(seconds * FPS // FPD):
        look(g, v)
        cmd[ia] = a(v[ia])
        g.cmd.copy_(rot_to_world(cmd, rot))
        g.advance()
        live = (g.done == 0) & (g.bon.sum(1) == 1)
        y, sp = (g.bp[..., 1] * g.bon).sum(1), (g.bv * g.bon[..., None]).sum(1).norm(dim=-1)
        if y0 is not None:
            w = live & last & (y0 * y < 0) & ((y - y0).abs() < 1)
            cross.append(sp[w])
        hand.append(g.mv[live, :2].norm(dim=-1).flatten())
        ball.append(sp[live])
        line += ((g.mp[live, :2, 1].abs() - RM) < 0.02).float().mean(1).sum().item()
        sec += live.sum().item() / (FPS // FPD)
        y0, last = y.clone(), live.clone()
    c, h, b = (torch.cat(z) for z in (cross, hand, ball))

    def q(x, *ps):
        x = x[torch.randperm(len(x), device=DEV)[:1_000_000]]
        return " / ".join(f"{x.quantile(p).item():.2f}" for p in ps)
    print(f"越過中線時的球速（中間值／前一成／最快 1%）：{q(c, .5, .9, .99)} 公尺每秒，每分鐘 {60 * len(c) / sec:.0f} 次")
    print(f"所有時間的球速（中間值／前一成）：{q(b, .5, .9)}；超過 {VSOFT} 的時間佔 {100 * (b > VSOFT).float().mean():.1f}%")
    print(f"擊球器速度（中間值／前一成／最快 1%）：{q(h, .5, .9, .99)}（上限 {VMAX}）")
    print(f"擊球器貼著中線（2 公分內）的時間佔 {100 * line / (sec * FPS // FPD):.1f}%")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path"), p.add_argument("--worlds", type=int, default=500)
    c = p.parse_args()
    run(NetAgent(c.path), c.worlds)
