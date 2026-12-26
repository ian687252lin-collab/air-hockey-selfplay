"""考試：兩個選手對打，同樣的開局換邊各打一次，算進球比例和勝率。

用法：python -m src.match 甲.pt 乙.pt --mode 0 --worlds 2000 --dly 16 --dly_b 16
"""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

import torch

from src import game, view
from src.base import ROOT
from src.game import FPD, FPS, MFFA, NP, TIME_LIMIT_S, VMAX, Game, rotations
from src.net import NACT, Policy, rot_to_world
from src.view import DIM, hide_mate, look

DEV = "cuda" if torch.cuda.is_available() else "cpu"


class NetAgent:
    """檔名後面加 @0.5 = 出手的隨機程度乘 0.5（@0 = 每次都選最想做的；不加 = 和訓練時一樣）"""

    def __init__(self, path, raw=False, temp=1.0, device=DEV):
        if isinstance(path, str) and "@" in path:
            path, t = path.rsplit("@", 1)
            temp = float(t)
        k = torch.load(path, map_location=device, weights_only=False) if not isinstance(path, dict) else path
        self.pi = Policy(k["kind"], k["width"], k.get("past", 0)).to(device).eval()
        self.pi.load_state_dict(k["raw" if raw else "pi"])
        self.temp, self.info = temp, k
        self.blind = bool(k.get("cfg", {}).get("blind", 0))      # 練的時候就看不到隊友
        c = k.get("cfg", {})
        self.every = int(c.get("fpd", FPD))                      # 練的時候每幾格想一次；考試照用（play 可以另外指定）
        self.vw = int(c.get("view", 0) + 2 * c.get("comm", 0))   # 練的時候打開哪些看畫面的選項（src/view.py）

    @torch.no_grad()
    def __call__(self, x):
        """看到的畫面 [n, DIM] -> 自己視角的速度命令 [n, 2]"""
        if self.blind:
            x = hide_mate(x.clone())
        o = self.pi.net(x).float()
        return self.pi.command(self.pi.pick(o / self.temp) if self.temp > 0 else o[..., :NACT].argmax(-1)).float()


class Still:
    def __call__(self, x):
        return torch.zeros(len(x), 2, device=x.device)


def seats_of_a(mode, W, device):
    """甲坐哪些位子：同樣的開局，每個位子都輪到"""
    w, k = torch.arange(W, device=device)[:, None], torch.arange(NP, device=device)[None]
    if mode == 0:
        return k == w % 2, 2
    if mode == 1:
        return k // 2 == w % 2, 2
    return k == w % 4, 4


@torch.no_grad()
def play(a, b, mode=0, worlds=2000, dly=16, dly_b=None, nk=None, nk_b=None, seed=123, device=DEV, max_s=None, pair=None, solo=False, every=None, every_b=None, vw=None, vw_b=None):
    """甲對乙。混戰時甲 1 個、乙 3 個。每桌剛好打完一場（不會偏好打得快的場）。
    every = 每幾格想一次（4 = 每秒 15 次）；vw = 看畫面的選項（src/view.py）。不給就照那個 AI 練的時候的設定，考官和舊的 AI 是 4 和 0"""
    from src.train import NK
    every, every_b = every or getattr(a, "every", FPD), every_b or getattr(b, "every", FPD)
    step = math.gcd(every, every_b)
    nk = NK if nk is None else nk
    dly_b, nk_b = dly if dly_b is None else dly_b, nk if nk_b is None else nk_b
    g = Game([mode] * worlds, device, seed)
    torch.manual_seed(seed)
    mine, same = seats_of_a(mode, worlds, device)
    pair = pair or same                                      # 幾桌共用同一個開局（換邊用）；量公平性時用 1
    if solo:                                                 # 2 打 1：乙那隊只有一個人，左右輪流
        assert mode == 1
        i = torch.arange(worlds, device=device)
        g.drop.copy_((2 * (1 - i % 2) + i // 2 % 2).int())
    g.dly.copy_(torch.where(mine, dly, dly_b))
    g.nk.copy_(torch.where(mine, nk, nk_b))
    g.vm.fill_(VMAX)
    g.vw.copy_(torch.where(mine, getattr(a, "vw", 0) if vw is None else vw, getattr(b, "vw", 0) if vw_b is None else vw_b))
    g.reset(0.0, pair=pair)
    rot = rotations(g.mode)
    v = torch.zeros(worlds, NP, DIM, device=device)
    cmd = torch.zeros(worlds, NP, 2, device=device)
    for f in range(0, int((max_s or TIME_LIMIT_S + 1) * FPS), step):
        if f % FPS == 0:                                     # 打完的桌子、出局的人不用再想（最強考官想一次很久）
            live = g.used & (g.on == 1) & (g.done == 0)[:, None]
            if not bool(live.any()):
                break
            ia, ib = (mine & live).nonzero(as_tuple=True), (~mine & live).nonzero(as_tuple=True)
        look(g, v)
        for z, i, n in ((a, ia, every), (b, ib, every_b)):
            if len(i[0]) and f % n == 0:                     # 還沒輪到的那一邊照上一次的命令走
                cmd[i] = z(g, *i) if getattr(z, "needs_game", False) else z(v[i])
        g.cmd.copy_(rot_to_world(cmd, rot))
        g.advance(step)
    n, sec = worlds, g.t.float() / FPS
    conc = g.goals.float()                                   # 每個方向的球門被進幾球
    r = dict(mode=mode, matches=n, median_s=sec.median().item(), limit=(sec >= TIME_LIMIT_S - 0.1).float().mean().item(),
             late=(g.late[:, 0].sum() / g.late[:, 1].sum().clamp(min=1)).item())
    if mode != MFFA:
        side = torch.arange(n, device=device) % 2
        c0, c2 = conc[:, 0], conc[:, 2]
        ga, gb = torch.where(side == 0, c2, c0), torch.where(side == 0, c0, c2)
        rew_a = torch.where(side == 0, g.rew[:, 0], g.rew[:, 1 if mode == 0 else 2])
        A, B = ga.sum().item(), gb.sum().item()
        p = A / max(A + B, 1)
        # 誤差用「一場」當單位算
        d = ga - p * (ga + gb)
        r.update(goals=A + B, share=p, share_err=1.96 * d.std().item() * math.sqrt(n) / max(A + B, 1),
                 win=(rew_a > 0).float().mean().item(),          # 平手不算贏
                 tie=(rew_a == 0).float().mean().item(),
                 seat0=(c2.sum() / (c0 + c2).sum().clamp(min=1)).item(),
                 win0=((g.rew[:, 0] > 0).float() + 0.5 * (g.rew[:, 0] == 0).float()).mean().item())     # 下方那隊的勝率，平手算一半
    else:
        top = g.rew >= g.rew.max(1, keepdim=True)[0] - 1e-6     # 並列第一就平分
        first = top.float() / top.sum(1, keepdim=True)
        p = (first * mine).sum(1)
        r.update(first=p.mean().item(), first_err=1.96 * p.std().item() / math.sqrt(n), seats=(first.sum(0) / first.sum().clamp(min=1)).tolist(),
                 goals=conc.sum().item())
    r["fouls"] = g.fouls.float().mean().item()               # 每場超過 7 秒幾次（混戰也含球停在出局的人那區，2 秒就重新開球）
    r["goals_per_min"] = r["goals"] / (sec.sum().item() / 60)
    return r


def show(r):
    return " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in r.items())


def make(name):
    """名稱 -> 選手：still、追球、預判、試打，或 .pt 檔"""
    from src.rules import EXAMINERS
    return Still() if name == "still" else EXAMINERS[name]() if name in EXAMINERS else NetAgent(name)


def rules_id():
    """規則和視野全部數字的代號：任何一個數字改了，代號就不同（舊規則的成績不能拿來和新規則的比）"""
    num = {n: v for m in (game, view) for n, v in vars(m).items() if n.isupper() and isinstance(v, (int, float))}
    s = hashlib.sha1(json.dumps(num, sort_keys=True).encode()).hexdigest()[:8]
    return s + (f"（{os.environ['HOCKEY']}）" if os.environ.get("HOCKEY") else "")


def unsaved():
    """src/ 裡有沒有還沒存版本的改動"""
    return bool(subprocess.run(["git", "status", "--porcelain", "src"], capture_output=True, text=True, cwd=ROOT).stdout.strip())


def stamp(*names):
    """選手的指紋：檔案內容（或考官程式）換了就不同，才不會同名重練後還拿到舊成績"""
    from src import rules
    files = [Path(rules.__file__) if n in rules.EXAMINERS else Path(ROOT, n.split("@")[0]) for n in names if n != "still"]
    return "+".join(hashlib.sha1(f.read_bytes()).hexdigest()[:8] if f.exists() else "沒有檔案" for f in files)


def record(note, a, b, r, **k):
    """每次考試都記一行，之後可以照同樣的設定重算"""
    f = ROOT / "reports" / "考試紀錄.csv"
    new = not f.exists()
    ver = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    ver += "＋未存的改動" if unsaved() else ""
    with open(f, "a", newline="", encoding="utf-8-sig" if new else "utf-8") as h:
        w = csv.writer(h)
        if new:
            w.writerow(["時間", "程式版本", "說明", "甲", "乙", "設定", "結果", "規則代號", "選手指紋"])
        w.writerow([time.strftime("%m-%d %H:%M"), ver, note, a, b, json.dumps(k, ensure_ascii=False),
                    json.dumps(r, ensure_ascii=False), rules_id(), stamp(a, b)])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("a"), p.add_argument("b")
    for n, d in (("mode", 0), ("worlds", 2000), ("dly", 16), ("dly_b", 16), ("seed", 123)):
        p.add_argument("--" + n, type=int, default=d)
    p.add_argument("--solo", action="store_true", help="2 打 1：乙只有一個人（--mode 1）")
    p.add_argument("--note", default="", help="有寫說明才會記進 reports/考試紀錄.csv")
    q = p.parse_args()
    k = dict(mode=q.mode, worlds=q.worlds, dly=q.dly, dly_b=q.dly_b, seed=q.seed, solo=q.solo)
    r = play(make(q.a), make(q.b), **k)
    print(show(r))
    if q.note:
        record(q.note, q.a, q.b, r, **k)
