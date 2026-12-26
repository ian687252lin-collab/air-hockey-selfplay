"""檢查「站在門口不動」是不是最好的防守（規則漏洞）：守的隊整場不動，看 AI 進攻幾次進幾球，和 AI 自己守比。

用法：python -m src.still_guard runs/名稱/final.pt            換球門寬度試：HOCKEY="GOAL22=0.3" python -m src.still_guard …
分開列兩種失分：被進球、球停在自己這邊滿 7 秒（2 對 2 算失一分，1 對 1 只換對手開球）。
一支擊球器正面擋得住「擊球器半徑＋球半徑」左右各 9.1 公分；2 對 2 兩個人平均站開。
"""
import argparse

import torch

from src.attack import Attack
from src.game import FPD, FPS, GOAL, GOAL22, MODE_NAMES, NP, RB, RM, VMAX, Game, rotations
from src.match import DEV, make
from src.net import rot_to_world
from src.train import NK
from src.view import DIM, look


@torch.no_grad()
def run(a, mode, still, worlds=400, sec=25, seed=5):
    """下面那隊是 AI；上面那隊 still=True 站著不動、False 也是 AI。回傳（進攻次數, 進攻進的球, 上面那隊滿 7 秒幾次, 比賽幾分鐘）"""
    n, off = mode + 1, (GOAL22 - RB) / 2 if mode else 0.0
    g = Game([mode] * worlds, DEV, seed)
    torch.manual_seed(seed)
    g.dly.fill_(16), g.nk.fill_(NK), g.vm.fill_(VMAX)
    g.reset(0.0)
    rot, v, cmd = rotations(g.mode), torch.zeros(worlds, NP, DIM, device=DEV), torch.zeros(worlds, NP, 2, device=DEV)
    spot = torch.tensor([[-off, 1 - RM], [off, 1 - RM]], device=DEV)[:n]
    s, tries, goals, held, frames = Attack(g), 0, 0, 0, 0
    for _ in range(int(sec * FPS // FPD)):
        look(g, v)
        cmd[:, :2 * n] = a(v[:, :2 * n].reshape(-1, DIM)).view(worlds, 2 * n, 2)
        w = rot_to_world(cmd, rot)
        if still:
            w[:, n:2 * n] = ((spot - g.mp[:, n:2 * n]) * 8).clamp(-VMAX, VMAX)
        g.cmd.copy_(w)
        for _ in range(4):
            up = g.bp[:, 0, 1] > 0                       # 滿 7 秒時會重新開球，所以先記住球在哪一邊
            s.step()
            tries, goals = tries + (s.start == 0).sum(), goals + (s.won & (s.goal == 1)).sum()
            held, frames = held + (s.foul & up).sum(), frames + s.live.sum()
    return int(tries), int(goals), int(held), int(frames) / 3600


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path"), p.add_argument("--worlds", type=int, default=400), p.add_argument("--seeds", type=int, default=3, help="換幾個種子合起來算")
    q = p.parse_args()
    a = make(q.path)
    print("| 玩法 | 球門 | 守的隊 | 進攻 | 進球 | 每次進攻的成功率 | 每分鐘被進 | 每分鐘滿 7 秒 |\n" + "|---" * 8 + "|")
    for mode, half in ((0, GOAL), (1, GOAL22)):
        for still in (True, False):
            t, k, h, m = (sum(x) for x in zip(*(run(a, mode, still, q.worlds, seed=5 + i) for i in range(q.seeds))))
            e = 1.96 * (k / t * (1 - k / t) / t) ** 0.5             # 95% 誤差；當作每次進攻互相獨立
            print(f"| {MODE_NAMES[mode]} | {200 * half:.0f} 公分 | {'站在門口不動' if still else '同一個 AI'} | {t} | {k} | {k / t:.1%}（±{e:.1%}） | {k / m:.2f} | {h / m:.2f} |", flush=True)


if __name__ == "__main__":
    main()
