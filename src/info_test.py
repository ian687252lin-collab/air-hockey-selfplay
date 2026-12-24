"""離線小實驗：AI 看到的是 0.267 秒前的畫面，多給它幾格更早的畫面，能不能把「現在」和「接下來誰進球」猜得更準？

做法：現成的 AI 自己打自己，錄下每次決定時看到的畫面；再用同樣大小的小網路，分別只看
  甲「推算到現在的畫面」、乙「甲＋沒推算過的舊畫面（反應時間之前，再往回 12 格）」、丙「真正的現況」（作弊，當上限）
去猜 ①球現在的位置 ②對手現在的位置 ③接下來 1.5 秒誰進球。用沒學過的資料算分數。
乙離丙越近，代表多給的畫面補回越多資訊；和甲差不多就不值得做。

用法：python -m src.info_test runs/e_base/final.pt     產出：reports/多看過去的畫面_離線實驗.md
加 --critic：改比「評分網路」該看什麼（真正的現況，要不要再加上兩邊各自以為的畫面），只印出來
"""
import argparse
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.base import ROOT
from src.game import FPS, NP, Game, rotations
from src.match import NetAgent
from src.net import rot_to_world
from src.view import BALL, BASE, DIM, ENT, SELF, look

DLY, AHEAD = 16, 23          # 反應格數；1.5 秒 = 23 次決定


@torch.no_grad()
def collect(path, W, steps, dev, seed=5):
    a, g = NetAgent(path, device=dev), Game([0] * W, dev, seed)
    torch.manual_seed(seed)
    g.dly.fill_(DLY), g.nk.fill_(0.28), g.reset(1.0)
    rot = rotations(g.mode)
    v, y = torch.zeros(W, NP, DIM, device=dev), torch.zeros(W, NP, DIM, device=dev)
    cmd, rows = torch.zeros(W, NP, 2, device=dev), []
    for t in range(steps + AHEAD + 60):
        look(g, v), look(g, y, True)
        if t >= 60:                                 # 前 4 秒讓球局自然一點
            sgn = torch.where(rot[:, :2, None] == 2, -1.0, 1.0)
            m = g.mp[:, :2]
            rows.append((v[:, :2].clone(), y[:, :2].clone(), (g.bp[:, :1] * sgn).clone(),
                         m.flip(1) * sgn, g.goals[:, [0, 2]].clone(), (g.t[:, None] > DLY + 12).expand(-1, 2)))
        cmd[:, :2] = a(v[:, :2].flatten(0, 1)).unflatten(0, (W, 2))
        g.cmd.copy_(rot_to_world(cmd, rot))
        g.advance(), g.reset(1.0, only_done=True)
    x, y, ball, opp, goals, ok = [torch.stack(r) for r in zip(*rows)]
    lost = goals[AHEAD:] - goals[:-AHEAD]           # 座位 0 守方向 0，座位 1 守方向 2
    scored = lost.flip(-1)
    who = torch.where((scored > 0) & (lost == 0), 1, torch.where((lost > 0) & (scored == 0), 2, 0))
    n = steps
    flat = lambda z: z[:n].flatten(0, 2)
    w = torch.arange(W, device=dev)[None, :, None].expand(n, W, 2).flatten()
    k = flat(ok)
    return [flat(z)[k] for z in (x, y, ball, opp)] + [who.flatten()[k], w[k], flat(x.flip(2))[k]]        # 最後一個：對手看到的畫面


def fit(X, Y, who, tr, te, epochs, dev):
    """同樣大小的網路學同樣久；回傳 球位置、對手位置平均差幾公分，和猜誰進球的分數（越低越準）"""
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-3
    X = ((X - mu) / sd).clamp(-6, 6)
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(X.shape[1], 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(), nn.Linear(512, 512), nn.SiLU(),
                        nn.Linear(512, 7)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    n, bs = len(tr), 4096
    total, i = epochs * (n // bs), 0
    for _ in range(epochs):
        for ix in tr[torch.randperm(n, device=dev)].split(bs)[:n // bs]:
            for q in opt.param_groups:
                q["lr"] = 1e-3 * 0.5 * (1 + math.cos(math.pi * i / total))
            o = net(X[ix])
            loss = 3 * (o[:, :4] - Y[ix]).unflatten(-1, (2, 2)).norm(dim=-1).mean() + F.cross_entropy(o[:, 4:], who[ix])
            opt.zero_grad(), loss.backward(), opt.step()
            i += 1
    with torch.no_grad():
        o = torch.cat([net(X[ix]) for ix in te.split(65536)])
        e = (o[:, :4] - Y[te]).unflatten(-1, (2, 2)).norm(dim=-1) * 100
    return e[:, 0].mean().item(), e[:, 1].mean().item(), F.cross_entropy(o[:, 4:], who[te]).item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("path"), p.add_argument("--worlds", type=int, default=6000), p.add_argument("--steps", type=int, default=60)
    p.add_argument("--epochs", type=int, default=12), p.add_argument("--dev", default="cuda"), p.add_argument("--critic", action="store_true")
    q = p.parse_args()
    x, y, ball, opp, who, w, x2 = collect(q.path, q.worlds, q.steps, q.dev)
    Y, test = torch.cat([ball, opp], -1), w >= int(q.worlds * 0.8)      # 用「哪一桌」分學習和考試，不會偷看
    tr, te = (~test).nonzero()[:, 0], test.nonzero()[:, 0]
    now = x[te]
    if q.critic:
        for name, X in (("真正的現況", y[:, :BASE]), ("真正的現況＋兩邊各自以為的畫面", torch.cat([y[:, :BASE], x[:, :BASE], x2[:, :BASE]], 1))):
            print(f"{name}：猜接下來 1.5 秒誰進球 {fit(X, Y, who, tr, te, q.epochs, q.dev)[2]:.4f}（越低越準；學習 {len(tr):,} 筆）", flush=True)
        return
    b0 = SELF + 3 * ENT
    foe = now[:, SELF:b0].unflatten(-1, (3, ENT))        # 對手放在三格裡的哪一格，兩個座位不一樣
    raw = [((now[:, b0 + 1:b0 + 3] - ball[te]).norm(dim=-1).mean() * 100).item(),
           ((foe[torch.arange(len(foe)), foe[..., 0].argmax(1)][:, 4:6] - opp[te]).norm(dim=-1).mean() * 100).item()]
    base = torch.bincount(who[tr], minlength=3).float() / len(tr)
    const = -(base.log()[who[te]]).mean().item()
    out = [f"# 多看過去的畫面有沒有用（離線實驗，1 對 1，反應 {DLY / FPS:.3f} 秒）", "",
           f"AI：{q.path}；學習 {len(tr):,} 筆、考試 {len(te):,} 筆（不同桌）；重算：`python -m src.info_test {q.path}`", "",
           "| 看得到什麼 | 球的位置差幾公分 | 對手的位置差幾公分 | 猜接下來 1.5 秒誰進球（越低越準） |", "|---|---|---|---|",
           f"| 不學，直接用程式推算的 | {raw[0]:.1f} | {raw[1]:.1f} | {const:.4f}（只報平均機率） |"]
    print("\n".join(out), flush=True)
    for name, X in (("甲：推算到現在的畫面", x[:, :BASE]), ("乙：甲＋沒推算過的舊畫面", x), ("丙：真正的現況（上限）", y[:, :BASE])):
        r = fit(X, Y, who, tr, te, q.epochs, q.dev)
        out.append(f"| {name} | {r[0]:.2f} | {r[1]:.2f} | {r[2]:.4f} |")
        print(out[-1], flush=True)
    if q.dev == "cuda":
        (ROOT / "reports" / "多看過去的畫面_離線實驗.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
