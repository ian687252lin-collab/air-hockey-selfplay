"""自我對戰訓練。只給輸贏分數（或 --goal：每進、失一球的分數），沒有任何「靠近球加分」之類的提示。

用法：python -m src.train --name 名稱 --minutes 10 --modes 1,0,0
產出：runs/名稱/（log.csv、各時間點的版本 *.pt）
"""
import argparse
import copy
import csv
import json
import math
import msvcrt
import os
import time
from pathlib import Path

import torch
from torch.func import functional_call, vmap

from src.base import ROOT, full_speed
from src.game import FPD, FPS, M22, MFFA, NK, NP, TIME_LIMIT_S, VMAX, Game, rotations
from src.net import BINS, Net, Policy, ValueDist, count, grow, rot_to_world
from src.view import DIM, OLD_FLAG, hide_mate, look

REACT = 16         # 0.267 秒
STYLE = 18         # 策略網路的這一格放自己的風格（考試和給人玩的時候是 0 = 不偏）；評分網路放在 OLD_FLAG 那一格


def config():
    p = argparse.ArgumentParser()
    a = p.add_argument
    a("--name", default="test")
    a("--minutes", type=float, default=10)
    a("--million", type=float, default=0, help="改用「練幾百萬次決定」當長度，--minutes 只當刻度；電腦同時跑別的也不會少練")
    a("--modes", default="1,0,0", help="三種玩法的桌數比例")
    a("--worlds", type=int, default=6144)
    a("--steps", type=int, default=32, help="每批每桌走幾次決定")
    a("--mb", type=int, default=16384)
    a("--epochs", type=int, default=1)
    a("--lr", type=float, default=3e-4)
    a("--lr_pow", type=float, default=1.0, help="學習步伐怎麼降：1 = 直線降到 3%%，2 = 前面降得比較快")
    a("--ent", type=float, default=0.05)
    a("--ent_end", type=float, default=0.005)
    a("--gamma", type=float, default=0.999)
    a("--lam", type=float, default=0.95)
    a("--clip", type=float, default=0.2)
    a("--keep", type=float, default=0.5, help="策略只學和預期差最多的這個比例")
    a("--action", default="grid")
    a("--width", type=int, default=256)
    a("--goal", type=float, default=0.0, help="1 對 1、2 對 2 改成每進一球 +這麼多、失一球 -這麼多，不看整場輸贏；0 = 只看整場輸贏")
    a("--gamma_goal", type=float, default=0.995, help="有 --goal 時，1 對 1、2 對 2 看多遠（0.995 約 13 秒；進球大約 20 秒一次）；混戰照 --gamma")
    a("--goal_ffa", type=float, default=0.0, help="混戰改成每丟一條命 -這麼多、其他還在場上的人平分 +這麼多，不看名次；0 = 只看名次")
    a("--next", type=int, default=0, help="1 = 1 對 1、2 對 2 只看下一球是誰進的：我進 +1、對方進 -1，時間不打折；打滿 7 分鐘就用評分網路估的分數接下去。要配 --goal")
    a("--warm", type=float, default=0, help="前幾百萬次決定只練評分網路、策略不動（換打分方式接著練時用，免得一開始照錯的評分亂學）")
    a("--fpd", type=int, default=FPD, help="每幾格想一次：4 = 每秒 15 次，2 = 每秒 30 次（考試會照用）")
    a("--view", type=int, default=0, help="1 = 推算到現在時，也算 2 對 2 隊友互相推擠")
    a("--no_path", type=int, default=0, help="1 = 對照組：拿掉「沒人碰的話，球接下來 1 秒會到哪」（那 17 格的權重固定是 0，等於看不到）")
    a("--comm", type=int, default=0, help="1 = 2 對 2 的隊友即時溝通：知道隊友真正在哪、正要往哪動")
    a("--past", type=int, default=0, help="1 = 也看沒推算過的舊畫面（反應時間之前，再往回 12 格）")
    a("--p_old", type=float, default=0.25)
    a("--p_mid", type=float, default=0.7)
    a("--dly", type=int, default=-1, help="固定反應格數；-1 = 每場隨機")
    a("--dly_max", type=int, default=24, help="隨機反應最慢幾格（36 = 0.6 秒，反應時間曲線要量到這裡）")
    a("--nk", type=float, default=-1)
    a("--vm_min", type=float, default=0.8, help="每場隨機的最快速度，最慢是正常的幾倍（1 = 大家都一樣）")
    a("--seed", type=int, default=0)
    a("--init", default="", help="從這個 .pt 接著練（先用比較好學的規則打底；寫進紀錄）")
    a("--p_fast", type=float, default=0.0, help="多少比例的比賽固定是「一邊 0.267 秒、另一邊 0.07～0.13 秒」")
    a("--p_drop", type=float, default=0.25, help="2 對 2 有多少比例變成 2 打 1")
    a("--blind", type=int, default=0, help="1 = 看不到隊友（標準 3 的對照組）")
    a("--target", default="", help="只跟這個 .pt 打，專門練來打敗它（標準 4 的破解者）")
    a("--target_temp", type=float, default=1.0, help="要打敗的那個 AI 出手的隨機程度（0 = 每次都選最想做的，和正式考試一樣）")
    a("--target_dly", type=int, default=-1, help="要打敗的那個 AI 反應幾格；-1 = 和自己一樣")
    a("--league", default="", help="慢打快陪練：這幾個 .pt（逗號分開）加上過去的自己，輪流當 --p_old 那些桌子的對手；那些桌子固定是「自己 0.267 秒、對手 0.1 秒」，手和速度照考試")
    a("--carry", default="", help="從這個中途存檔接下去練：決定次數、學習步伐都接著算，只有後半段的練法不同（和 --million 一起用）")
    a("--weak", type=int, default=0, help="1 = 打舊版的桌子有一半改成「自己 0.267 秒，對手是反應快但比較弱的舊版」")
    a("--style", type=float, default=0, help="每場隨機的風格：一半的人進球算 1+s、失球算 1-s（s 在 ±這個數字之間，正的愛進攻、負的愛防守）；要配 --goal")
    a("--pool_every", type=float, default=0, help="每幾分鐘多留一個舊版當對手（第 2、4、6、8 分鐘也留）；0 = 只有存檔的時間點")
    a("--resume", action="store_true", help="有存檔就接著練（過夜用）")
    a("--save_min", type=float, default=5, help="每幾分鐘存一次，之後可以接著練")
    a("--marks", type=int, default=20, help="整段訓練留下幾個時間點的版本")
    return p.parse_args()


class Trainer:
    def __init__(s, c, device="cuda"):
        s.c, s.dev = c, device
        torch.manual_seed(c.seed)
        torch.set_float32_matmul_precision("high")
        share = [float(x) for x in c.modes.split(",")]
        n = [round(c.worlds * x / sum(share)) for x in share]
        n[max(range(3), key=lambda i: n[i])] += c.worlds - sum(n)
        modes = torch.cat([torch.full((k,), i) for i, k in enumerate(n)])
        modes = modes[torch.randperm(c.worlds)]
        s.g = Game(modes, device, c.seed)
        s.g.p_drop = c.p_drop
        if c.target:
            c.p_old, c.dly, c.nk = 1.0, REACT if c.dly < 0 else c.dly, NK if c.nk < 0 else c.nk      # 和考試一樣的身體
        s.g.vw.fill_(c.view + 2 * c.comm)
        s.own = (c.dly if c.dly >= 0 else REACT, c.nk if c.nk >= 0 else NK)      # 考試時自己的反應、手的誤差（陪練、慢打快的桌子用）
        s.rot = rotations(modes.to(device))
        s.seat = s.g.used.flatten().nonzero()[:, 0]            # 有人坐的座位
        s.A = len(s.seat)
        s.srot = s.rot.flatten()[s.seat]
        s.smode = s.g.mode[:, None].expand(-1, NP).flatten()[s.seat]
        # 一部分桌子的對手是過去的自己（4 個位置，各放一個舊版）
        s.slot = torch.full((c.worlds,), -1, device=device)
        for m in range(3):                         # 每種玩法各留一部分，四個舊版平均分
            i = (s.g.mode == m).nonzero()[:, 0]
            i = i[:int(len(i) * c.p_old) // 4 * 4]
            s.slot[i] = torch.arange(len(i), device=device) % 4
        k = torch.arange(NP, device=device)[None]
        mine = torch.where(s.g.mode[:, None] == M22, k < 2, k < 1)
        s.mine, s.weak = mine, (s.slot >= 2) if c.weak else torch.zeros_like(s.slot, dtype=torch.bool)      # weak：對手快但弱的桌子
        s.old_seat = ((s.slot[:, None] >= 0) & ~mine).flatten()[s.seat]
        s.sslot = s.slot[:, None].expand(-1, NP).flatten()[s.seat]
        s.slot_idx = [((s.sslot == i) & s.old_seat).nonzero()[:, 0] for i in range(4)]
        s.pi, s.vf = Policy(c.action, c.width, c.past).to(device), Net(BINS, c.width, c.past).to(device)
        if c.init or c.carry:
            k = torch.load(c.init or c.carry, map_location=device, weights_only=False)
            same = grow if c.past and not k.get("past", 0) else dict
            s.pi.load_state_dict(same(k["raw"])), s.vf.load_state_dict(same(k["vf"]))
            if c.comm and not k["cfg"].get("comm", 0):
                with torch.no_grad():
                    s.pi.net.ent[0].weight[:, 12:14] = 0         # 隊友的命令放在這兩格，以前固定是 0、權重沒練過：先歸零，一開始打法才不變
        if c.no_path:                                            # 球的第 7～23 格：1 秒內的 6 個位置、會進哪個門、多久後進（src/view.py）
            for net in (s.pi.net, s.vf):
                w = net.ball[0].weight
                with torch.no_grad():
                    w[:, 7:24] = 0
                w.register_hook(lambda d: torch.cat([d[:, :7], torch.zeros_like(d[:, 7:24]), d[:, 24:]], 1))
        s.ema = copy.deepcopy(s.pi)
        s.opt = torch.optim.Adam([*s.pi.parameters(), *s.vf.parameters()], lr=c.lr, eps=1e-5, fused=True)
        s.vd = ValueDist(device)
        s.gam = torch.where(s.smode == MFFA, c.gamma_goal if c.goal_ffa > 0 else c.gamma, 1.0 if c.next else c.gamma_goal if c.goal > 0 else c.gamma)
        s.adv_w = torch.where((s.smode != MFFA) & bool(c.next), c.goal, 1.0)       # 只看下一球時分數是 ±1：學的時候縮回和混戰一樣的大小
        s.pool, s.wr, s.slot_v = [], [], [0] * 4
        s.wf = []                                  # 自己 0.267 秒打「快的舊版」的進球比例；-1 = 還沒量過
        s.slot_par = {k: torch.stack([v] * 4) for k, v in s.pi.state_dict().items()}
        n = min(len(i) for i in s.slot_idx)
        s.old_idx = torch.stack([i[:n] for i in s.slot_idx]) if n else None
        assert n == 0 or n * 4 == s.old_seat.sum(), "四個舊版的座位數要一樣"
        s.league = [torch.load(f, map_location=device, weights_only=False)["pi"] for f in c.league.split(",") if f]
        for q in s.league:
            s.pool.append(s.calm(q)), s.wr.append(0.5), s.wf.append(-1.0)
        s.add_old()
        if c.target:
            s.pool[0] = torch.load(c.target, map_location=device, weights_only=False)["pi"]
            s.pool[0] = s.calm(s.pool[0])
            s.pick_old()
        s.view = torch.zeros(c.worlds, NP, DIM, device=device)
        s.view2 = torch.zeros_like(s.view)
        T, A = c.steps, s.A
        z = lambda *sh, **k: torch.zeros(*sh, device=device, **k)
        s.b = dict(x=z(T, A, DIM), y=z(T, A, DIM), logp=z(T, A), v=z(T + 1, A), r=z(T, A),
                   end=z(T, A, dtype=torch.bool), ok=z(T, A, dtype=torch.bool),
                   **{k: z(T, c.worlds, dtype=torch.bool) for k in ("done", "won", "late")},
                   a=z(T, A, dtype=torch.long) if c.action == "grid" else z(T, A, 2))
        s.bias = z(c.worlds, NP)
        s.bodies(torch.ones(c.worlds, dtype=torch.bool, device=device))
        s.g.reset(1.0)
        s.stat = dict(matches=0, limit=0)
        s.total = s.updates = 0
        if c.carry:
            s.total = k["decisions"]
        s.slot_w, s.slot_n = torch.zeros(4, device=device), torch.zeros(4, device=device)
        s.slot_g = torch.zeros(2, 4, device=device)              # 打四個舊版：進幾球、失幾球

    # ---- 身體條件：每場隨機，AI 只知道自己的 ----
    def bodies(s, which):
        g, c, W = s.g, s.c, s.c.worlds
        d = torch.randint(0, c.dly_max + 1, (W, NP), device=s.dev, dtype=torch.int32)
        d = torch.where(torch.rand(W, NP, device=s.dev) < 0.5, REACT, d) if c.dly < 0 else torch.full_like(d, c.dly)
        if c.p_fast > 0:                           # 反應慢的一邊：1 對 1、2 對 2 是一隊，混戰是一個人
            k = torch.arange(NP, device=s.dev)[None]
            side = torch.randint(0, 4, (W, 1), device=s.dev)
            slow = torch.where(g.mode[:, None] == MFFA, k == side, s.rot == side % 2 * 2)
            fd = torch.where(slow, s.own[0], torch.randint(4, 9, (W, NP), device=s.dev, dtype=torch.int32))
            d = torch.where(torch.rand(W, 1, device=s.dev) < c.p_fast, fd, d).int()
        d = torch.where(s.weak[:, None], torch.where(s.mine, s.own[0], torch.randint(4, 9, (W, NP), device=s.dev, dtype=torch.int32)), d).int()
        if c.league:
            d = torch.where(s.slot[:, None] >= 0, torch.where(s.mine, s.own[0], 6), d).int()
        if c.target and c.target_dly >= 0:
            d = torch.where(s.mine, d, c.target_dly).int()
        nk = NK * (0.5 + torch.rand(W, NP, device=s.dev)) if c.nk < 0 else torch.full((W, NP), c.nk, device=s.dev)
        low = 1.0 if c.target else c.vm_min
        vm = VMAX * (low + (1 - low) * torch.rand(W, NP, device=s.dev))
        if c.league:                               # 陪練的桌子：手和速度也照考試
            nk, vm = torch.where(s.slot[:, None] >= 0, s.own[1], nk), torch.where(s.slot[:, None] >= 0, VMAX, vm)
        m = which[:, None]
        if c.style > 0:                            # 同一隊風格一樣；混戰每個人自己一種
            q = c.style * (2 * torch.rand(W, NP, device=s.dev) - 1) * (torch.rand(W, NP, device=s.dev) < 0.5)
            s.bias = torch.where(m, q.gather(1, s.rot.long()), s.bias)
        g.dly.copy_(torch.where(m, d, g.dly))
        g.nk.copy_(torch.where(m, nk, g.nk))
        g.vm.copy_(torch.where(m, vm, g.vm))

    # ---- 過去的自己 ----
    def calm(s, q):
        """選項的分數放大，就等於出手沒那麼隨機（--target_temp 0 = 幾乎每次都選最想做的）"""
        return {n: v / max(s.c.target_temp, 0.01) if n in ("net.head.weight", "net.head.bias") else v for n, v in q.items()}

    def add_old(s):
        if s.c.target and s.pool:
            return                             # 破解者的對手永遠是同一個
        q = copy.deepcopy(s.pi.state_dict())
        s.pool.append(s.calm(q) if s.c.league else q)
        s.wr.append(0.5), s.wf.append(-1.0)

    def pick_old(s):
        """越難打贏的舊版抽越多；「快但弱」的對手則挑和自己勢均力敵的（進球比例接近一半）"""
        p = torch.tensor([1.0 if s.c.league else (1 - w) ** 2.5 + 0.01 for w in s.wr])      # 陪練名單輪流打，不偏重最強的那幾個
        even = torch.tensor([math.exp(-((w - 0.5) / 0.1) ** 2) + 0.002 if w >= 0 else 0.3 for w in s.wf])
        for i in range(4):
            j = int(torch.multinomial(even if s.c.weak and i >= 2 else p, 1))
            s.slot_v[i] = j
            for k, v in s.pool[j].items():
                s.slot_par[k][i].copy_(v)

    def observe(s):
        look(s.g, s.view), look(s.g, s.view2, True)
        x, y = s.view.flatten(0, 1)[s.seat], s.view2.flatten(0, 1)[s.seat]
        hard = torch.tensor([1 - (max(s.wf[j], 0) if s.c.weak and i >= 2 else s.wr[j]) for i, j in enumerate(s.slot_v)], device=s.dev)
        if s.c.blind:
            hide_mate(x)
        y[:, OLD_FLAG] = (s.sslot >= 0).float()
        if s.c.style > 0:                          # 對手是不是舊版，看下一格（有多難打）是不是 0 就知道
            x[:, STYLE] = y[:, OLD_FLAG] = s.bias.flatten()[s.seat]
        y[:, OLD_FLAG + 1] = torch.where(s.sslot >= 0, hard[s.sslot.clamp(min=0)], 0.0)
        return x, y

    @torch.no_grad()
    def rollout(s):
        g, b, c = s.g, s.b, s.c
        for t in range(c.steps):
            x, y = s.observe()
            with torch.autocast("cuda", torch.bfloat16, enabled=s.dev == "cuda"):
                d = s.pi.dist(x)
                a = s.pi.pick(s.pi.raw(d))
                b["v"][t] = s.vd.mean(s.vf(y))
                logp = s.pi.logp(d, a)
                if s.old_idx is not None:
                    a[s.old_idx] = s.pi.pick(vmap(lambda q, z: functional_call(s.pi, q, (z,)))(s.slot_par, x[s.old_idx]))
            b["x"][t], b["y"][t], b["a"][t], b["logp"][t] = x, y, a, logp
            b["ok"][t] = (g.on.flatten()[s.seat] == 1) & ~s.old_seat
            g.cmd.view(-1, 2)[s.seat] = rot_to_world(s.pi.command(a), s.srot)
            lost, on = g.lost.clone(), g.on.clone()
            g.advance(c.fpd)
            end = g.end.flatten()[s.seat] == 1
            b["end"][t] = end
            b["r"][t] = g.rew.flatten()[s.seat] * end
            if c.goal > 0:
                b["r"][t] = torch.where(s.smode == MFFA, b["r"][t], c.goal * s.goal_diff(g.lost - lost))
            if c.goal_ffa > 0:
                b["r"][t] = torch.where(s.smode == MFFA, c.goal_ffa * s.life_diff(g.lost - lost, on), b["r"][t])
            if c.next:
                two, d = s.smode != MFFA, s.goal_diff(g.lost - lost)
                late = ((g.done == 1) & (g.t >= int(TIME_LIMIT_S * FPS)))[:, None].expand(-1, NP).flatten()[s.seat] & (d == 0)
                b["r"][t] = torch.where(two, torch.where(late, b["v"][t], d), b["r"][t])        # 時間到：不好不壞（分數 = 原本的估計）
                b["end"][t] |= two & (d != 0)                       # 進球就算一段結束，後面的球不往回算
            if s.old_idx is not None:                              # 進球算給當時在場上的那個舊版（一場常常跨好幾個舊版）
                dl = (g.lost - lost).float()
                ffa = g.mode == MFFA
                got, gave = torch.where(ffa, dl[:, 1:].sum(1) / 3, dl[:, 2]), dl[:, 0]
                for i in range(4):
                    m = s.slot == i
                    s.slot_g[0, i] += (got * m).sum()
                    s.slot_g[1, i] += (gave * m).sum()
            done = g.done == 1
            b["done"][t], b["won"][t], b["late"][t] = done, g.rew[:, 0] > 0.3, g.t >= int(TIME_LIMIT_S * FPS)
            g.reset(c.p_mid, only_done=True)
            s.bodies(done)
        _, y = s.observe()
        with torch.autocast("cuda", torch.bfloat16, enabled=s.dev == "cuda"):
            b["v"][c.steps] = s.vd.mean(s.vf(y))
        s.finish()

    def goal_diff(s, lost):
        """這次決定裡，每個座位的隊伍進幾球減失幾球（滿 7 秒算被進一球的也算）"""
        down, up = lost[:, 0:1].float(), lost[:, 2:3].float()       # 下方、上方的球門被進幾球
        got, gave = torch.where(s.rot == 0, up, down), torch.where(s.rot == 0, down, up)
        return ((1 + s.bias) * got - (1 - s.bias) * gave).flatten()[s.seat]

    def life_diff(s, lost, on):
        """混戰：這次決定裡丟的命；丟命的人 -1，其他當時還在場上的人平分 +1"""
        d, on = lost.float(), on.float()
        others = (d.sum(1, keepdim=True) - d) / (on.sum(1, keepdim=True) - 1).clamp(min=1)
        return (((1 + s.bias) * others - (1 - s.bias) * d) * on).flatten()[s.seat]

    def finish(s):
        """記錄這一批裡結束的比賽；更新對舊版的勝率"""
        done, won = s.b["done"], s.b["won"]
        s.stat["matches"] += done.sum()
        s.stat["limit"] += (done & s.b["late"]).sum()
        for i in range(4):
            m = done & (s.slot == i)
            s.slot_w[i] += (won & m).sum()
            s.slot_n[i] += m.sum()

    def learn(s, frac):
        c, b = s.c, s.b
        T = c.steps
        adv, last = torch.zeros_like(b["r"]), 0
        for t in reversed(range(T)):
            live = ~b["end"][t]
            delta = b["r"][t] + s.gam * b["v"][t + 1] * live - b["v"][t]
            last = delta + s.gam * c.lam * live * last
            adv[t] = last
        ret = adv + b["v"][:T]
        idx = b["ok"].flatten().nonzero()[:, 0]
        x, y, a, logp0 = b["x"].flatten(0, 1), b["y"].flatten(0, 1), b["a"].flatten(0, 1), b["logp"].flatten()
        adv, ret = (adv * s.adv_w).flatten(), ret.flatten()
        A = adv[idx]
        ev = 1 - (ret[idx] - b["v"][:T].flatten()[idx]).var() / ret[idx].var().clamp(min=1e-8)
        keep = idx if c.keep >= 1 else idx[A.abs() >= A.abs().kthvalue(max(1, int(len(A) * (1 - c.keep))))[0]]
        sd = A.std().clamp(min=1e-5)
        ent_c = c.ent * (c.ent_end / c.ent) ** frac
        for q in s.opt.param_groups:
            q["lr"] = c.lr * max((1 - frac) ** c.lr_pow, 0.03)
        log, warm = [], s.total < c.warm * 1e6
        for _ in range(c.epochs):
            pv = idx[torch.randperm(len(idx), device=s.dev)]
            pa = keep[torch.randperm(len(keep), device=s.dev)]
            n = max(1, len(pv) // c.mb)
            for iv, ia in zip(pv.chunk(n), pa.chunk(n)):
                with torch.autocast("cuda", torch.bfloat16, enabled=s.dev == "cuda"):
                    d = s.pi.dist(x[ia])
                    v = s.vf(y[iv])
                logp, H = s.pi.logp(d, a[ia]), s.pi.entropy(d).mean()
                lr = logp - logp0[ia]
                ad = (adv[ia] - A.mean()) / sd
                pg = -torch.min(ad * lr.exp(), ad * lr.exp().clamp(1 - c.clip, 1 + c.clip)).mean()
                vl = s.vd.loss(v, ret[iv]).mean()
                loss = 0.5 * vl if warm else pg - ent_c * H + 0.5 * vl
                s.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(s.pi.parameters(), 0.5)
                torch.nn.utils.clip_grad_norm_(s.vf.parameters(), 0.5)
                s.opt.step()
                s.updates += 1
                log.append(torch.stack([pg.detach(), vl.detach(), H.detach(), ((lr.exp() - 1) - lr).mean().detach(),
                                        ((lr.exp() - 1).abs() > c.clip).float().mean()]))
        with torch.no_grad():
            for p, q in zip(s.ema.parameters(), s.pi.parameters()):
                p.lerp_(q, 0.02)
        s.total += len(idx)
        return torch.stack(log).mean(0).tolist() + [ev.item(), sd.item()]

    def save(s, path, minute):
        torch.save(dict(vf=s.vf.state_dict(), pi=s.ema.state_dict(), raw=s.pi.state_dict(), kind=s.c.action, width=s.c.width, past=s.c.past,
                        minute=minute, decisions=s.total, cfg=vars(s.c)), path)

    # ---- 中斷後接著練 ----
    def save_state(s, path, minute):
        d = dict(pi=s.pi.state_dict(), vf=s.vf.state_dict(), ema=s.ema.state_dict(), opt=s.opt.state_dict(),
                 pool=s.pool, wr=s.wr, wf=s.wf, total=s.total, updates=s.updates, minute=minute, cfg=vars(s.c))
        tmp = path.with_suffix(".tmp")
        torch.save(d, tmp)
        os.replace(tmp, path)                     # 先寫暫存檔再換名字，寫到一半斷電也不會壞

    def load_state(s, path):
        d = torch.load(path, map_location=s.dev, weights_only=False)
        for k in ("pi", "vf", "ema", "opt"):
            getattr(s, k).load_state_dict(d[k])
        s.pool, s.wr, s.total, s.updates = d["pool"], d["wr"], d["total"], d["updates"]
        s.wf = d.get("wf", [-1.0] * len(s.pool))
        return d["minute"]

    def clock(s, t0):
        """練到第幾分鐘；有 --million 時照決定次數換算"""
        return s.c.minutes * s.total / (s.c.million * 1e6) if s.c.million else (time.time() - t0) / 60

    def run(s):
        c = s.c
        out = ROOT / "runs" / c.name
        out.mkdir(parents=True, exist_ok=True)
        (out / "config.json").write_text(json.dumps(vars(c) | {"暫時換掉的規則": os.environ.get("HOCKEY", "")}, ensure_ascii=False, indent=1), encoding="utf-8")
        state = out / "state.pt"
        again = c.resume and state.exists()
        el0 = s.load_state(state) if again else s.clock(0) if c.carry else 0.0
        f = open(out / "log.csv", "a" if again else "w", newline="", encoding="utf-8")
        w = csv.writer(f)
        if again:
            print(f"從第 {el0:.1f} 分鐘接著練", flush=True)
        else:
            w.writerow("分鐘 決定數 每秒決定 場數 進球每分 平均秒 時間到 熵 策略變化 截斷 評分準度 優勢大小 對舊版勝率".split())
        print(f"策略 {count(s.pi):,} 個參數，評分 {count(s.vf):,}；選手 {s.A}", flush=True)
        marks = sorted({c.minutes * i / c.marks for i in range(1, c.marks + 1)} | ({2.0} if c.minutes > 2 else set())
                       | {c.minutes * 0.02})                # 2% 的版本：標準 1 的對手
        marks = [m for m in marks if m > el0]
        extra = {2.0, 4.0, 6.0, 8.0} | {c.pool_every * i for i in range(1, int(c.minutes / c.pool_every) + 1)} if c.pool_every else set()
        extra = sorted(m for m in extra if m > el0 and all(abs(m - q) > 0.01 for q in marks))
        tl = ts = time.time()
        t0 = tl - el0 * 60
        it = it0 = 0                               # it0、n0、g0：上次寫紀錄時的數字
        n0 = s.total
        g0 = s.g.goals.sum().item()
        while True:
            el = s.clock(t0)
            if el >= c.minutes:
                break
            if it % 20 == 0 and (out / "stop").exists():
                s.save_state(state, el)
                return print("收到停止要求，已存檔", flush=True)
            if it % 40 == 0:                       # 換一批舊版對手，並更新勝率
                sw, sn = s.slot_w.tolist(), s.slot_n.tolist()
                for i in range(4):
                    if sn[i] > 20:
                        j = s.slot_v[i]
                        s.wr[j] = 0.5 * s.wr[j] + 0.5 * sw[i] / sn[i]
                for i, (got, gave) in enumerate(s.slot_g.T.tolist()):
                    if c.weak and i >= 2 and got + gave > 50:
                        j, share = s.slot_v[i], got / (got + gave)
                        s.wf[j] = share if s.wf[j] < 0 else 0.5 * s.wf[j] + 0.5 * share
                s.slot_w.zero_(), s.slot_n.zero_(), s.slot_g.zero_()
                s.pick_old()
            s.rollout()
            L = s.learn(el / c.minutes)
            it += 1
            el = s.clock(t0)
            while marks and el >= marks[0]:
                m = marks.pop(0)
                s.save(out / f"m{m:05.1f}.pt", m)
                s.add_old()
            while extra and el >= extra[0]:
                extra.pop(0), s.add_old()
            if time.time() - ts > c.save_min * 60:
                s.save_state(state, el)
                ts = time.time()
            if time.time() - tl > (15 if c.minutes <= 30 else 60) or el >= c.minutes:
                dt, tl = time.time() - tl, time.time()
                st = {k: float(v) for k, v in s.stat.items()}
                gl = s.g.goals.sum().item()
                mins = (it - it0) * c.steps * c.worlds * c.fpd / FPS / 60
                row = [round(el, 2), s.total, round((s.total - n0) / dt), int(st["matches"]),
                       round((gl - g0) / max(mins, 1e-9), 2), round(mins * 60 / max(st["matches"], 1), 1),
                       round(st["limit"] / max(st["matches"], 1), 3), round(L[2], 2), round(L[3], 4), round(L[4], 3),
                       round(L[5], 3), round(L[6], 4), f"{min(s.wr):.2f}~{max(s.wr):.2f}"]
                w.writerow(row), f.flush()
                print(" ".join(map(str, row)), flush=True)
                s.stat = dict(matches=0, limit=0)
                n0, g0, it0 = s.total, gl, it
        s.save(out / "final.pt", c.minutes)
        if c.weak:
            print("打「快的舊版」的進球比例：", " ".join(f"{w:.2f}" for w in s.wf), flush=True)
        print(f"完成：{s.total:,} 次決定、{s.updates} 次更新、{(time.time() - t0) / 60:.1f} 分鐘，"
              f"顯示卡記憶體最高 {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)


def only_one(out):
    """同一組同時只能有一個程式在練（看守程式被強制關掉時，它開的訓練會繼續活著）：請舊的存檔停下來，再由新的接手"""
    out.mkdir(parents=True, exist_ok=True)
    f = open(out / "lock", "a+")
    for _ in range(90):
        try:
            f.seek(0), msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            (out / "stop").unlink(missing_ok=True)
            return f                              # 程式結束（或當掉）時 Windows 會自動解開
        except OSError:
            (out / "stop").touch(), time.sleep(2)
    raise SystemExit("同一組已經有另一個程式在練，而且叫不停，所以不練了")


if __name__ == "__main__":
    full_speed()
    cfg = config()
    lock = only_one(ROOT / "runs" / cfg.name)
    Trainer(cfg).run()
