"""量規則：一場多久、多少場打到計時器響、會不會有人抱著球不打（滿 7 秒就換對手開球）。

用法：python -m src.rules_check runs/名稱/m105.0.pt --worlds 600
加環境變數 HOCKEY="FRICTION=0.3" 可以看換規則數字會怎樣（AI 沒有針對新規則重練，只能當參考）。
同一個版本自己打自己（反應 0.267 秒），每桌打完一場。
"""
import argparse

import torch

from src.game import FPD, FPS, LIVES, MODE_NAMES, NB, NP, TIME_LIMIT_S, VMAX, WIN_GOALS, Game, rotations
from src.match import DEV, NetAgent
from src.net import rot_to_world
from src.train import NK
from src.view import DIM, look


@torch.no_grad()
def run(a, mode, worlds, seed=77):
    g = Game([mode] * worlds, DEV, seed)
    torch.manual_seed(seed)
    g.dly.fill_(16), g.nk.fill_(NK), g.vm.fill_(VMAX)
    g.reset(0.0)
    rot, v = rotations(g.mode), torch.zeros(worlds, NP, DIM, device=DEV)
    cmd = torch.zeros(worlds, NP, 2, device=DEV)
    own = torch.full((worlds, NB), -1, device=DEV)            # 球現在在誰那邊
    held = torch.zeros(worlds, NB, device=DEV)                # 已經待了幾秒
    segs = []
    ia = g.used.nonzero(as_tuple=True)
    for _ in range(int(TIME_LIMIT_S + 1) * FPS // FPD):
        look(g, v)
        cmd[ia] = a(v[ia])
        g.cmd.copy_(rot_to_world(cmd, rot))
        n0 = g.goals.sum(1)
        g.advance()
        more = g.goals.sum(1) > n0
        x, y = g.bp[..., 0], g.bp[..., 1]
        now = torch.where(y < 0, 0, 2) if mode != 2 else torch.stack([-y, x, y, -x], -1).argmax(-1)
        now = torch.where((g.bon == 1) & (g.done == 0)[:, None], now, -1)
        change = (now != own) | more[:, None]
        segs.append(held[change & (own >= 0)])
        held = torch.where(change, 0.0, held + 4 / 60)
        own = now
        if bool((g.done == 1).all()):
            break
    s, sec = torch.cat(segs), g.t.float() / 60
    q = lambda k, p: k.quantile(p).item()
    f = lambda k: 100 * k.float().mean().item()
    goal = f"先進 {WIN_GOALS} 球" if mode != 2 else f"每人 {LIVES} 條命"
    tie = f"{f(g.rew[:, 0] == 0):.1f}%" if mode != 2 else "—"
    print(f"| {MODE_NAMES[mode]}（{goal}） | {q(sec, .5):.0f} 秒 | {q(sec, .9):.0f} 秒 | {f(sec >= TIME_LIMIT_S - 0.1):.1f}% | {g.goals.sum().item() / sec.sum().item() * 60:.1f} "
          f"| {q(s, .5):.1f} 秒 | {q(s, .99):.1f} 秒 | {g.fouls.float().mean().item():.2f} 次 | {tie} |", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path"), p.add_argument("--worlds", type=int, default=600), p.add_argument("--modes", default="012")
    c = p.parse_args()
    print(f"{c.path}，自己打自己，每種玩法 {c.worlds} 場\n")
    print("| 玩法 | 一場中間值 | 九成的場在多久內打完 | 打滿時間 | 每分鐘進球 | 球待在一邊多久（中間值） | 最久的 1% | 每場超過 7 秒幾次 | 平手 |")
    print("|---|---|---|---|---|---|---|---|---|")
    ag = NetAgent(c.path)
    for m in map(int, c.modes):
        run(ag, m, c.worlds)
