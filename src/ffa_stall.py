"""混戰的「滿 7 秒」發生在誰的區：還在場上的人（算失一條命），還是已經出局的人（沒人能去打，只能等重新開球）。

用法：python -m src.ffa_stall runs/名稱/final.pt [更多 .pt]
"""
import sys

import torch

from src.game import FPD, FPS, NB, NP, TIME_LIMIT_S, VMAX, Game, rotations
from src.match import DEV, make
from src.net import rot_to_world
from src.train import NK
from src.view import DIM, look


@torch.no_grad()
def measure(path, worlds=300, seed=9):
    a, g = make(path), Game([2] * worlds, DEV, seed)
    g.dly.fill_(16), g.nk.fill_(NK), g.vm.fill_(VMAX)
    g.reset(0.0, pair=1)
    rot, v, W = rotations(g.mode), torch.zeros(worlds, NP, DIM, device=DEV), torch.arange(worlds, device=DEV)
    r = dict(出局區=0, 場上區=0, 進球=0, 出局區球秒=0.0, 全部球秒=0.0)
    for _ in range(int((TIME_LIMIT_S + 1) * FPS // FPD)):
        look(g, v)
        cmd = a(v.view(-1, DIM)).view(worlds, NP, 2)
        g.cmd.copy_(rot_to_world(cmd, rot))
        live, on, lost, fouls, goals = g.done == 0, g.on.clone(), g.lost.sum(1), g.fouls.clone(), g.goals.sum()
        if not live.any():
            break
        ball = (g.bon == 1) & live[:, None]
        dead = torch.stack([on[W, g.side[:, b].clamp(0, 3)] == 0 for b in range(NB)], 1) & ball
        r["出局區球秒"] += dead.sum().item() / (FPS // FPD)
        r["全部球秒"] += ball.sum().item() / (FPS // FPD)
        g.advance()
        f, k = g.fouls - fouls, (g.goals.sum() - goals).item()
        cost = (g.lost.sum(1) - lost).sum().item() - k          # 沒進球卻丟的命 = 滿 7 秒丟的
        r["進球"] += k
        r["場上區"] += cost
        r["出局區"] += f.sum().item() - cost
    n = worlds
    return (f"每場：進球丟命 {r['進球'] / n:.1f}、滿 7 秒丟命 {r['場上區'] / n:.1f}、球停在出局的人那區滿 7 秒 {r['出局區'] / n:.1f} 次；"
            f"球在出局區的時間佔 {r['出局區球秒'] / r['全部球秒']:.0%}；一場中間值 {g.t.float().median().item() / FPS:.0f} 秒")


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(f, measure(f), flush=True)
