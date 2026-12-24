"""瞄準測驗：校正「手的準度」，讓 AI 的手不會比人準。

做法和人類研究用的來回點擊測驗相同：兩個目標輪流點，量每次停下來的位置散多開、花多久，
換算成每秒幾位元 = log2(實際距離 / 有效寬度 + 1) / 時間，有效寬度 = 4.133 × 落點標準差。
人用滑鼠大約每秒 3.7～4.9 位元，這裡規定 AI 的手最好也不超過 4.3。
控制方法把速度上限、修正強度都掃過一遍，取最好的那個（等於假設 AI 會用最好的方法瞄準）。

用法：python -m src.aim_test   產出：reports/瞄準測驗.csv
"""
import csv
import itertools
import math

import torch

from src.base import ROOT
from src.game import DEC_PER_SEC, M11, VMAX, Game, rotations
from src.net import rot_to_world
from src.view import DIM, look

LIMIT = 4.3


@torch.no_grad()
def run(nks, dly, reps=8, taps=24, device="cuda"):
    dist, times = (0.25, 0.45, 0.7), (4, 5, 6, 7, 8, 10, 12, 15, 18, 22)
    caps, gains = (0.25, 0.4, 0.55, 0.7, 0.85, 1.0), (4.0, 7.0, 11.0)
    grid = list(itertools.product(nks, dist, times, caps, gains))
    c = torch.tensor(grid, device=device).repeat_interleave(reps, 0)
    nk, D, T, cap, gain = c.T
    W = len(c)
    g = Game([M11] * W, device, 11)
    g.reset()
    g.done.fill_(0)
    g.t.fill_(-10**8)
    g.dly.fill_(dly), g.nk.copy_(nk[:, None].expand(-1, 4))
    v, rot = torch.zeros(W, 4, DIM, device=device), rotations(g.mode)
    side, clock = torch.ones(W, device=device), torch.zeros(W, device=device)
    n = torch.zeros(W, device=device)
    S = {k: torch.zeros(W, 2, device=device) for k in ("n", "x", "xx")}    # 兩個目標分開算
    for _ in range(int(max(times) * taps)):
        look(g, v)
        for k in range(2):
            goal = torch.stack([side * D / 2, torch.full_like(D, -0.5)], -1)
            left = (T - clock) / DEC_PER_SEC                      # 還剩多少時間
            d = goal - v[:, k, :2]
            need = d / left.clamp(min=1 / DEC_PER_SEC)[:, None] * 1.3
            u = d * gain[:, None]
            u = torch.where((need.norm(dim=-1) > u.norm(dim=-1))[:, None], need, u)
            u = u * (cap * VMAX / u.norm(dim=-1).clamp(min=1e-6)).clamp(max=1)[:, None]
            g.cmd[:, k] = rot_to_world(u, rot[:, k])
        g.advance()
        clock += 1
        hit = clock >= T
        x = g.mp[:, 0, 0]
        i = (side > 0).long()
        ok = hit & (n >= 4)
        for name, q in (("n", torch.ones_like(x)), ("x", x), ("xx", x * x)):
            S[name][torch.arange(W, device=device), i] += torch.where(ok, q, 0)
        n += hit
        side = torch.where(hit, -side, side)
        clock = torch.where(hit, 0, clock)
    m = {k: q.view(len(grid), reps, 2).sum(1) for k, q in S.items()}
    mean = m["x"] / m["n"]
    var = (m["xx"] / m["n"] - mean**2).clamp(min=1e-9).mean(1)
    amp = (mean[:, 1] - mean[:, 0]).clamp(min=0)
    tp = torch.log2(amp / (4.133 * var.sqrt()) + 1) / (T.view(-1, reps)[:, 0] / DEC_PER_SEC)
    out = []
    tp = tp.view(len(nks), len(dist), len(times), -1)
    for i, q in enumerate(nks):
        best = tp[i].amax(-1)                                     # 每個距離×時間，取最好的控制方法
        out.append((q, best.mean().item(), best.max().item(), [round(z, 2) for z in best.amax(1).tolist()]))
    return out


def main():
    nks = [0.08, 0.11, 0.14, 0.17, 0.2, 0.23, 0.26, 0.3]
    rows = []
    for dly in (6, 16):
        for q, mean, top, per in run(nks, dly):
            rows.append((dly / 60, q, round(mean, 2), round(top, 2), *per))
            print(f"反應 {dly / 60:.3f} 秒 誤差 {q:.2f}：平均 {mean:.2f}、最好 {top:.2f} 位元/秒，三種距離最好 {per}")
    (ROOT / "reports").mkdir(exist_ok=True)
    with open(ROOT / "reports" / "瞄準測驗.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["反應秒", "手的誤差", "平均位元每秒", "最好位元每秒", "近", "中", "遠"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
