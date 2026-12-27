"""比賽打很久，是因為會守，還是在拖時間？同一個 AI 自己打自己（1 對 1），從頭打到尾，逐格記錄。

用法：python -m src.long_match main_a,main_b,main_c,main_d        產出：reports/比賽多久.csv、.md
- 球放著沒打：開球之後球速還沒超過每秒 0.3 公尺的時間（有人開球前拖多久）。
- 一次進攻：最後碰球的是這一隊，而且球到了對方半場（src/attack.py）。守得好 = 對方每次進攻的成功率低。
- 每場都打完，不截斷，因為比分會影響它拖不拖。
"""
import csv
import sys

import torch

from src.attack import Attack
from src.base import ROOT
from src.game import FPS, NP, TIME_LIMIT_S, VMAX, Game, rotations
from src.match import DEV, make
from src.net import rot_to_world
from src.view import DIM, look

OUT = ROOT / "reports" / "比賽多久"
HEAD = ("誰", "場數", "一場中間值（秒）", "打滿7分鐘", "球放著沒打的時間", "每分鐘進攻", "進攻成功率", "每分鐘進球", "扣掉放著的時間，每分鐘進球")


@torch.no_grad()
def run(name, worlds=300, dly=16, nk=0.28, seed=97):
    a = make(f"runs/{name}/final.pt@0")
    g = Game([0] * worlds, DEV, seed)
    torch.manual_seed(seed)
    g.dly.fill_(dly), g.nk.fill_(nk), g.vm.fill_(VMAX), g.vw.fill_(a.vw)
    g.reset(0.0)
    rot, v, cmd = rotations(g.mode), torch.zeros(worlds, NP, DIM, device=DEV), torch.zeros(worlds, NP, 2, device=DEV)
    seat, s = g.used.bool(), Attack(g)
    wait = torch.ones(worlds, dtype=torch.bool, device=DEV)              # 開球以後還沒有人打
    n = torch.zeros(4, device=DEV)                                      # 比賽幾格、放著幾格、進攻幾次、進攻進的球
    goals = torch.zeros((), device=DEV)
    for f in range(int((TIME_LIMIT_S + 1) * FPS)):
        if f % a.every == 0:
            look(g, v)
            cmd[seat] = a(v[seat])
            g.cmd.copy_(rot_to_world(cmd, rot))
        s.step()
        new = (s.goal >= 0) | s.foul
        wait = new | (wait & (g.bv[:, 0].norm(dim=-1) <= 0.3))
        n += torch.stack([s.live.sum(), (wait & s.live).sum(), (s.start >= 0).sum(), s.won.sum()])
        goals += (s.goal >= 0).sum()
        if f % FPS == 0 and bool((g.done != 0).all()):
            break
    sec = g.t.float() / FPS
    live, held, att, won = n.tolist()
    m = live / FPS / 60
    return (name, worlds, round(sec.median().item()), round((sec >= TIME_LIMIT_S - 0.1).float().mean().item(), 3), round(held / live, 3), round(att / m, 1),
            round(won / att, 4), round(goals.item() / m, 2), round(goals.item() / (m * (1 - held / live)), 2))


if __name__ == "__main__":
    names = sys.argv[1].split(",")
    f = OUT.with_suffix(".csv")
    old = {r[0]: r for r in list(csv.reader(open(f, encoding="utf-8-sig")))[1:]} if f.exists() else {}
    for q in names:
        old[q] = [str(x) for x in run(q)]
        print(dict(zip(HEAD, old[q])), flush=True)
        with open(f, "w", newline="", encoding="utf-8-sig") as h:
            csv.writer(h, lineterminator="\n").writerows([HEAD, *old.values()])
    p = lambda x: f"{100 * float(x):.1f}%"
    md = ["# 比賽打很久，是會守還是在拖？", "", "同一個 AI 自己打自己（1 對 1，反應 0.267 秒、手的誤差 0.28），從頭打到尾（`python -m src.long_match`）。", "", "| " + " | ".join(HEAD) + " |", "|" + "---|" * len(HEAD),
          *("| " + " | ".join([r[0], r[1], r[2], p(r[3]), p(r[4]), r[5], p(r[6]), r[7], r[8]]) + " |" for r in old.values())]
    OUT.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")
