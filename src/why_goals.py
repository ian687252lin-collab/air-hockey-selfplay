"""1 對 1：甲打乙時，雙方各攻幾次、成功率多少、進的球是怎麼進的（找弱點用）。

用法：python -m src.why_goals runs/名稱/final.pt 試打 --dly 16 --dly_b 6 --worlds 200
一次進攻的定義在 src/attack.py：最後碰球的是這一隊，而且球到了對方半場。進的球分成：守的人完全沒碰到、碰到了還是進。
"""
import argparse
import math

import torch

from src.attack import Attack
from src.game import FPD, FPS, NP, RM, VMAX, Game, rotations
from src.match import DEV, make, seats_of_a
from src.net import rot_to_world
from src.train import NK
from src.view import DIM, look

DT = 4 / 60        # 兩次決定隔幾秒


@torch.no_grad()
def run(a, b, worlds, dly, dly_b, sec, front=0.0, seed=79, nk=NK):
    every, every_b = getattr(a, "every", FPD), getattr(b, "every", FPD)                 # 每幾格想一次
    step = math.gcd(every, every_b)
    W = torch.arange(worlds, device=DEV)
    g = Game([0] * worlds, DEV, seed)
    torch.manual_seed(seed)
    mine, _ = seats_of_a(0, worlds, DEV)
    g.dly.copy_(torch.where(mine, dly, dly_b)), g.nk.fill_(nk), g.vm.fill_(VMAX)
    g.reset(0.0, pair=2)
    rot, v, cmd = rotations(g.mode), torch.zeros(worlds, NP, DIM, device=DEV), torch.zeros(worlds, NP, 2, device=DEV)
    ia, ib = (mine & g.used).nonzero(as_tuple=True), (~mine & g.used).nonzero(as_tuple=True)
    is_a = mine[:, :2]                                              # 下方、上方的人是不是甲
    z = lambda x=0.0, k=torch.float: torch.full((worlds,), x, device=DEV, dtype=k)
    th, sp, bank, dback, doff, met, back, s = z(), z(), z(), z(), z(), z(0, torch.bool), z(0, torch.bool), Attack(g)
    att, conv = torch.zeros(2, device=DEV), torch.zeros(2, device=DEV)
    goals = {k: [] for k in ("scorer", "met", "bank", "speed", "sec", "back", "far")}
    frames, own = 0, torch.zeros(2, 2, device=DEV)                  # own[誰, 哪種] = 送給對方的球：0 自己射門彈回來進的、1 其他自己打進自己的門
    for t in range(0, int(sec * FPS), step):
        look(g, v)
        if t % every == 0:
            cmd[ia] = a(v[ia])
        if t % every_b == 0:
            cmd[ib] = b(v[ib])
        w = rot_to_world(cmd, rot)
        if front > 0:                                         # 甲不准退到離球門線 front 公尺以內
            up = torch.where(rot == 0, 1.0, -1.0)
            low = (front + RM - 1 - g.mp[..., 1] * up) / DT
            w[..., 1] = torch.where(mine, torch.maximum(w[..., 1] * up, low) * up, w[..., 1])
        g.cmd.copy_(w)
        for _ in range(step):
            vx0, x0, now = g.bv[:, 0, 0].clone(), g.bp[:, 0, 0].abs().clone(), g.t.clone()
            s.step()
            frames += s.live.sum()
            i = s.won.nonzero()[:, 0]
            j = ((s.goal >= 0) & ~s.won).nonzero()[:, 0]
            if len(j):
                own += torch.bincount((~is_a[j, s.goal[j]]).long() * 2 + (~back[j]).long(), minlength=4).view(2, 2)
            if len(i):
                by = is_a[i, 1 - s.goal[i]]                                        # 進球的人是不是甲
                goals["scorer"].append((~by).long()), goals["met"].append(met[i])
                for n, q in (("bank", bank), ("speed", sp), ("sec", (now - th) / 60), ("back", dback), ("far", doff)):
                    goals[n].append(q[i].float())
                conv += torch.bincount((~by).long(), minlength=2)
            i = (s.start >= 0).nonzero()[:, 0]
            if len(i):
                att += torch.bincount((~is_a[i, s.start[i]]).long(), minlength=2)
            back = torch.where(s.start >= 0, True, back & ~s.hit)                  # 射門之後還沒有人碰過
            met = (met & (s.start < 0)) | (s.hit & (s.open >= 0) & (s.team != s.open))       # 這次進攻守的人碰到過球
            hit = s.hit                                                            # 誰碰都要記：直接把對方的射門打回去也是出手。以前這種漏記，會從對方出手開始算（12/27 改正）；下面只用「守的人沒碰到」的進球，最後碰球的一定是進球的人
            d = g.mp[W, 1 - s.who.clamp(min=0)]                                    # 對面守的人
            th = torch.where(hit, now.float(), th)
            sp, bank = torch.where(hit, g.bv[:, 0].norm(dim=-1), sp), torch.where(hit, 0.0, bank)
            dback, doff = torch.where(hit, 1 - d[:, 1].abs(), dback), torch.where(hit, 1 - g.bp[:, 0, 1].abs(), doff)
            bank = bank + ((g.bv[:, 0, 0] * vx0 < 0) & ~s.hit & (x0 > 0.4) & (s.goal < 0))
        if bool((g.done == 1).all()):
            break
    return att, conv, {k: torch.cat(q).cpu() for k, q in goals.items()}, frames.item() / 3600, own.cpu() / (frames.item() / 3600)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a"), p.add_argument("b"), p.add_argument("--worlds", type=int, default=200)
    p.add_argument("--dly", type=int, default=16), p.add_argument("--dly_b", type=int, default=6)
    p.add_argument("--sec", type=float, default=60, help="每場只看前幾秒")
    p.add_argument("--nk", type=float, default=NK, help="手的誤差大小；0 = 不歪")
    p.add_argument("--front", type=float, default=0, help="甲不准退到離球門線幾公尺以內（實驗用）")
    q = p.parse_args()
    att, conv, x, mins, own = run(make(q.a), make(q.b), q.worlds, q.dly, q.dly_b, q.sec, q.front, nk=q.nk)
    more = f"，甲至少離球門線 {q.front} 公尺" if q.front else ""
    print(f"\n{q.a}（反應 {q.dly / 60:.2f} 秒）對 {q.b}（{q.dly_b / 60:.2f} 秒），1 對 1 {q.worlds} 場、各看前 {q.sec:.0f} 秒{more}\n")
    print("| 進攻的人 | 每分鐘進攻 | 成功率 | 每分鐘進球 | 守的人碰到還是進 | 沒碰到的：直接進 | 反彈 | 出手球速 | 出手到進門 | 出手時離自己球門 | 守的人那時離球門 |\n|" + "---|" * 11)
    for k, n in ((0, "甲"), (1, "乙")):
        m = x["scorer"] == k
        c = m & ~x["met"]
        med = lambda s: x[s][c].median().item()
        print(f"| {n} | {att[k] / mins:.1f} | {conv[k] / att[k].clamp(min=1):.1%} | {conv[k] / mins:.2f} | {x['met'][m].float().mean():.0%} | "
              f"{(x['bank'][c] == 0).float().mean():.0%} | {(x['bank'][c] > 0).float().mean():.0%} | {med('speed'):.1f} | {med('sec'):.2f} 秒 | "
              f"{med('far'):.2f} 公尺 | {med('back'):.2f} 公尺 |")
    for k, n in ((0, "甲"), (1, "乙")):
        print(f"{n}每分鐘送給對方（不算在上面）：自己射門沒進、彈回來進自己的門 {own[k, 0]:.2f} 球，其他自己打進自己的門 {own[k, 1]:.2f} 球")


if __name__ == "__main__":
    main()
