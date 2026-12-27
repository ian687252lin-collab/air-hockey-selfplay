"""輪到它開球時，把球放幾秒才打？自己打自己、兩邊身體一樣、固定出手，每場看前 150 秒。照每個 AI 練時的設定量（每幾格想一次、隊友溝通）。

用法：python -m src.serve_hold 名稱[,名稱…] [--old]      --old = 手會歪、反應 0.267 秒（四個正式版的身體）；不加 = 手不歪
產出：reports/開球放幾秒.csv（同一個版本、同樣的身體再量一次會換掉舊的那列）
"""
import csv
import sys

import torch

from src.base import ROOT
from src.game import FPS, NP, VMAX, Game, rotations
from src.match import DEV, NetAgent
from src.net import rot_to_world
from src.view import DIM, look

HEAD = ["版本", "玩法", "反應（格）", "手的誤差", "開球次數", "領先", "平手", "落後1分", "落後2分以上", "平均"]
MODES = ("1 對 1", "2 對 2")


@torch.no_grad()
def holds(name, mode, dly, nk, W=768, sec=150, seed=3):
    """每一次開球：[領先幾球, 放了幾秒]。放到比賽打完、或滿 7 秒算失球，也算到那一刻"""
    a = NetAgent(str(ROOT / f"runs/{name}/final.pt"), temp=0.0)
    g = Game([mode] * W, DEV, seed)
    torch.manual_seed(seed)
    g.dly.fill_(dly), g.nk.fill_(nk), g.vm.fill_(VMAX), g.vw.fill_(a.vw)
    g.reset(0.0)
    rot, x, cmd = rotations(g.mode), torch.zeros(W, NP, DIM, device=DEV), torch.zeros(W, NP, 2, device=DEV)
    seat = g.used.bool()
    on, t0, gap = torch.ones(W, dtype=torch.bool, device=DEV), torch.zeros(W, device=DEV), torch.zeros(W, device=DEV)
    out = []
    for f in range(0, sec * FPS, a.every):
        look(g, x)
        cmd[seat] = a(x[seat])
        g.cmd.copy_(rot_to_world(cmd, rot))
        lost, fouls = g.lost.clone(), g.fouls.clone()
        g.advance(a.every)
        now, live = (f + a.every) / FPS, g.done == 0
        new = ((g.lost != lost).any(-1) | (g.fouls != fouls).reshape(W, -1).any(-1)) & live
        hit = on & ((g.bv[:, 0].norm(dim=-1) > .3) | new | ~live)
        if hit.any():
            out.append(torch.stack([gap[hit], now - t0[hit]], 1))
        on = (on & ~hit) | (new & (g.bp[:, 0, 1].abs() > .2))
        if new.any():
            side = torch.where(g.bp[:, 0, 1] < 0, 0, 2)
            w = torch.arange(W, device=DEV)
            gap = torch.where(new, (g.lost[w, 2 - side] - g.lost[w, side]).float(), gap)
            t0 = torch.where(new, torch.full_like(t0, now), t0)
        if not live.any():
            break
    return torch.cat(out)


def table(e):
    """[開球次數, 領先, 平手, 落後 1 分, 落後 2 分以上, 平均]，太少次的那格空著"""
    z = [e[(e[:, 0] >= a) & (e[:, 0] <= b), 1] for a, b in ((1, 9), (0, 0), (-1, -1), (-9, -2))]
    return [len(e)] + [round(q.mean().item(), 2) if len(q) > 20 else "" for q in z] + [round(e[:, 1].mean().item(), 2)]


def main():
    old, f = "--old" in sys.argv, ROOT / "reports" / "開球放幾秒.csv"
    rows = {}
    if f.exists():
        rows = {tuple(r[:4]): r for r in list(csv.reader(open(f, encoding="utf-8-sig")))[1:]}
    print("| " + " | ".join(HEAD) + " |", flush=True)
    for n in sys.argv[1].split(","):
        for mode in (0, 1):
            body = (16 if NetAgent(str(ROOT / f"runs/{n}/final.pt"), device="cpu").every == 4 else 17, 0.28 if old else 0.0)
            r = [str(c) for c in (n, MODES[mode], *body, *table(holds(n, mode, *body)))]
            rows[tuple(r[:4])] = r
            print("| " + " | ".join(r) + " |", flush=True)
            with open(f, "w", encoding="utf-8-sig", newline="") as h:
                csv.writer(h, lineterminator="\n").writerows([HEAD, *rows.values()])


if __name__ == "__main__":
    main()
