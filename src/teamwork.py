"""2 對 2 的分工和傳球：兩個隊友各站哪裡、多少次進攻是隊友先碰過再打出去的、傳過球比較容易進嗎。

用法：python -m src.teamwork runs/名稱/final.pt [其他版本 …] --worlds 600 --sec 40
產出：reports/合作分析.md、reports/站位_名稱.csv（畫站位圖用）。每個版本都是自己打自己、反應 0.267 秒。
一次進攻的定義在 src/attack.py；球到對面之前兩個隊友都碰過，算「傳過球」。連著幾格黏在一起只算碰一下。
"""
import argparse
import csv

import torch

from src.attack import Attack
from src.base import ROOT
from src.game import FPD, FPS, GOAL22, NP, RB, RM, VMAX, Game, rotations
from src.match import DEV, make
from src.net import rot_to_world
from src.train import NK
from src.view import DIM, look

NX, NY = 25, 25            # 站位圖把半場切成幾格（寬 1 公尺、深 1 公尺，一格 4 公分）


@torch.no_grad()
def run(a, worlds, sec, dly=16, seed=80, nk=NK):
    every = getattr(a, "every", FPD)                                         # 每幾格想一次
    g = Game([1] * worlds, DEV, seed)
    torch.manual_seed(seed)
    g.dly.fill_(dly), g.nk.fill_(nk), g.vm.fill_(VMAX)
    g.reset(0.0)
    W, rot = torch.arange(worlds, device=DEV), rotations(g.mode)
    v, cmd = torch.zeros(worlds, NP, DIM, device=DEV), torch.zeros(worlds, NP, 2, device=DEV)
    ia = g.used.nonzero(as_tuple=True)
    up = torch.tensor([1.0, 1.0, -1.0, -1.0], device=DEV)
    z = lambda x, k=torch.long: torch.full((worlds,), x, device=DEV, dtype=k)
    at, last, touched, passed = Attack(g), z(-1), z(0), z(0, torch.bool)     # 這次球在自己這邊：最後誰碰、碰幾下、傳過沒
    shot = z(-1)                                                             # 正在進行的進攻：0 沒傳過、1 傳過
    count, scored, touches = torch.zeros(2, device=DEV), torch.zeros(2, device=DEV), []
    heat = torch.zeros(3, NX * NY, device=DEV)     # 球在對面：後面那個、前面那個；球在自己這邊：沒有去處理球的那個
    back, front, apart, rest, cover, frames = [], [], [], [], [], 0
    for _ in range(int(sec * FPS / every)):
        look(g, v)
        cmd[ia] = a(v[ia])
        g.cmd.copy_(rot_to_world(cmd, rot))
        for f in range(every):
            at.step()
            frames += at.live.sum()
            scored += torch.bincount(shot[at.won & (shot >= 0)], minlength=2)
            again = at.fresh & (last // 2 == at.who // 2)                    # 同一隊再碰一下
            passed = torch.where(at.fresh, again & (passed | (last != at.who)), passed)
            touched = torch.where(at.fresh, torch.where(again, touched + 1, 1), touched)
            m = at.start >= 0                                                # 開始進攻：把這次球在自己這邊碰幾下、傳過沒記下來
            count += torch.bincount(passed[m].long(), minlength=2)
            touches.append(touched[m])
            shot = torch.where(m, passed.long(), torch.where(at.open < 0, -1, shot))
            last = torch.where(m | (at.open < 0) & (at.who < 0), -1, torch.where(at.fresh, at.who, last))
        y, side = g.bp[:, 0, 1], at.side
        d = (g.mp - g.bp[:, :1]).norm(dim=-1)
        ok = (g.done == 0) & (y.abs() > 0.05)
        deep, x = g.mp[..., 1] * up + 1 - RM, g.mp[..., 0]                   # 擊球器邊緣離自己球門線、左右位置
        for t in (0, 1):
            p, q = 2 * t, 2 * t + 1
            far = ok & (side != t)
            b = torch.where(deep[:, p] <= deep[:, q], p, q)                  # 比較靠近球門的那個
            o = 4 * t + 1 - b
            db, do, xb, xo = deep[W, b], deep[W, o], x[W, b] * up[p], x[W, o] * up[p]
            back.append(db[far]), front.append(do[far]), apart.append((xb - xo).abs()[far])
            # 兩個人合起來擋住球門多寬（從正前方看；只算離球門 20 公分內的人）
            lo, hi = -(GOAL22 - RB), GOAL22 - RB
            s = torch.linspace(lo, hi, 41, device=DEV)[None]
            hid = (((s - xb[:, None]).abs() < RM + RB) & (db < 0.2)[:, None]) | (((s - xo[:, None]).abs() < RM + RB) & (do < 0.2)[:, None])
            cover.append(hid.float().mean(1)[far])
            near = ok & (side == t)
            c = torch.where(d[:, p] <= d[:, q], q, p)                        # 沒有去處理球的那個
            rest.append(deep[W, c][near])
            for i, (e, h, w) in enumerate(((db, xb, far), (do, xo, far), (deep[W, c], x[W, c] * up[p], near))):
                n = ((h[w] + 0.5) * NX).long().clamp(0, NX - 1) + NX * ((e[w] + RM) * NY).long().clamp(0, NY - 1)
                heat[i] += torch.bincount(n, minlength=NX * NY)
        if bool((g.done == 1).all()):
            break
    c = lambda k: torch.cat(k).float().cpu()
    return dict(count=count.cpu(), scored=scored.cpu(), touches=c(touches), back=c(back), front=c(front), apart=c(apart),
                rest=c(rest), cover=c(cover), heat=(heat / heat.sum(1, keepdim=True)).cpu(), minutes=frames.item() / 3600)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("paths", nargs="+"), p.add_argument("--worlds", type=int, default=600), p.add_argument("--sec", type=float, default=40)
    q = p.parse_args()
    out = ["# 2 對 2 的分工和傳球", "", f"球門 {200 * GOAL22:.0f} 公分。每個版本自己打自己 {q.worlds} 場、各看前 {q.sec:.0f} 秒，反應 0.267 秒。距離是擊球器邊緣到自己球門線，都取中間值。", "",
           "| 版本 | 球在對面時：後面的人離球門 | 前面的人離球門 | 兩人左右差 | 合起來擋住球門 | 球在自己這邊時：沒去打球的人離球門 | 每次進攻碰幾下 | 傳過球的進攻 | 傳過的成功率 | 沒傳的成功率 |",
           "|" + "---|" * 10]
    for path in q.paths:
        r, name = run(make(path), q.worlds, q.sec), path.replace("\\", "/").split("/")[-2] if "/" in path else path
        cm = lambda k: f"{100 * r[k].median():.0f} 公分"
        n, s = r["count"], r["scored"]
        e = 196 * (s / n * (1 - s / n) / n).sqrt()                         # 95% 誤差（百分點）；當作每次進攻互相獨立
        out.append(f"| {name} | {cm('back')} | {cm('front')} | {cm('apart')} | {r['cover'].mean():.0%} | {cm('rest')} | {r['touches'].mean():.1f} | "
                   f"{n[1] / n.sum():.0%} | {100 * s[1] / n[1]:.1f}%（±{e[1]:.1f}） | {100 * s[0] / n[0]:.1f}%（±{e[0]:.1f}） |")
        with open(ROOT / "reports" / f"站位_{name}.csv", "w", encoding="utf-8-sig", newline="\n") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["哪一種", "左右格", "前後格", "比例"])
            for i, s in enumerate(("球在對面_後面的人", "球在對面_前面的人", "球在自己這邊_沒去打球的人")):
                w.writerows([s, j % NX, j // NX, f"{x:.6f}"] for j, x in enumerate(r["heat"][i].tolist()))
    print("\n".join(out[4:]))
    (ROOT / "reports" / "合作分析.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
