"""把 AI 上架到 models/ 給人玩，順便校正畫面右邊的「藍方贏的機會」。

每進一球就給分的 AI，評分說的是「接下來十幾秒誰會多進球」，不是整場贏的機會，所以要換算：
1. 讓它自己打自己幾百場，記下每個時刻的評分，和下一球實際是誰進的 → 算出「評分」換成「藍方進下一球的機會」的倍數；
2. 用現在的比分、剩下的時間、平均多久進一球，算出整場贏的機會（下一球照第 1 步，之後的球一人一半）。
混戰：拿第一的機會 = 還在場上的人比「評分 × k ＋ 剩幾條命 × life」，差越多機會差越大；兩個倍數也用自己打自己校正。
用法：python -m src.chance runs/名稱/final.pt "顯示的名稱"
產出：models/顯示的名稱.pt（檔案裡多了 chance），並印出「說的機會」和「實際贏的比例」對照表
"""
import math
import sys
from functools import lru_cache

import torch

from src.base import ROOT
from src.game import FPS, LIVES, MFFA, MODE_NAMES, NP, TIME_LIMIT_S, VMAX, WIN_GOALS, Game, rotations
from src.match import NetAgent
from src.net import BINS, Net, ValueDist, rot_to_world
from src.view import DIM, look

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def body(cfg):
    """考試的身體（反應幾格、手的誤差）：練的時候身體固定的 AI 就用那個身體，其他是 0.267 秒、手照常"""
    from src.train import NK, REACT
    return (cfg["dly"] if cfg.get("dly", -1) >= 0 else REACT), (cfg["nk"] if cfg.get("nk", -1) >= 0 else NK)


@lru_cache(4096)
def win_chance(a, b, p, goals):
    """現在 a 比 b；下一球由 a 進的機會是 p，之後一人一半；剩下的時間平均還會進 goals 球。平手算一半。"""
    if max(a, b) >= WIN_GOALS:
        return float(a > b)
    state, total, left, pn = {(a, b): 1.0}, 0.0, 1.0, math.exp(-goals)
    for n in range(2 * WIN_GOALS):
        now = sum(q * (x > y or 0.5 * (x == y)) for (x, y), q in state.items())
        total, left = total + pn * now, left - pn
        nxt = {}
        for (x, y), q in state.items():
            if max(x, y) >= WIN_GOALS:
                nxt[x, y] = nxt.get((x, y), 0) + q
                continue
            w = p if n == 0 else 0.5
            nxt[x + 1, y] = nxt.get((x + 1, y), 0) + q * w
            nxt[x, y + 1] = nxt.get((x, y + 1), 0) + q * (1 - w)
        state, pn = nxt, pn * goals / (n + 1)
    return total + left * now


def chance(value, cal, a, b, seconds):
    """value：評分；cal：校正出來的（倍數, 每秒幾球）"""
    p = 1 / (1 + math.exp(-cal["k"] * value))
    return win_chance(a, b, round(p, 2), round(cal["rate"] * seconds, 1))


def ffa_chance(values, lost, on, cal):
    """混戰每個人拿第一的機會 [..., 4]：出局的是 0，加起來是 1"""
    s = cal["k"] * values + cal["life"] * (LIVES - lost)
    return s.masked_fill(on != 1, -1e9).softmax(-1)


def fit_ffa(values, lost, on, first):
    """找出讓「說的機會」最符合「最後誰拿第一」的兩個倍數；first 是每個人拿第一的比例（並列就平分）"""
    q = torch.zeros(2, dtype=torch.double, requires_grad=True)
    v, l, first = values.double(), lost.double(), first.double()
    opt = torch.optim.LBFGS([q], max_iter=100, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        p = ffa_chance(v, l, on, dict(k=q[0], life=q[1]))
        e = -(first * p.clamp(min=1e-9).log()).sum(-1).mean()
        e.backward()
        return e
    opt.step(loss)
    return dict(k=q[0].item(), life=q[1].item())


@torch.no_grad()
def games_ffa(path, worlds, seed):
    """混戰自己打自己：每秒記一次每個人的（評分, 丟幾條命, 還在不在），和最後誰拿第一"""
    a = NetAgent(path, device=DEV)
    react, nk = body(a.info["cfg"])
    vf, vd = Net(BINS, a.info["width"], a.info.get("past", 0)).to(DEV).eval(), ValueDist(DEV)
    vf.load_state_dict(a.info["vf"])
    g = Game([MFFA] * worlds, DEV, seed)
    g.dly.fill_(react), g.nk.fill_(nk), g.vm.fill_(VMAX), g.vw.fill_(a.vw)
    g.reset(0.0, pair=1)
    rot, v, rows = rotations(g.mode), torch.zeros(worlds, NP, DIM, device=DEV), []
    w = torch.zeros_like(v)
    for t in range(0, int((TIME_LIMIT_S + 1) * FPS), a.every):
        look(g, v)
        if t % FPS == 0:
            if bool((g.done == 1).all()):
                break
            look(g, w, True)
            rows.append(torch.stack([vd.mean(vf(w.flatten(0, 1))).view(worlds, NP), g.lost.float(), g.on.float(),
                                     (g.done == 0).float()[:, None].expand(-1, NP)], 1))
        g.cmd.copy_(rot_to_world(a(v.flatten(0, 1)).view(worlds, NP, 2), rot))
        g.advance(a.every)
    top = (g.rew >= g.rew.max(1, keepdim=True)[0] - 1e-6).float()
    first = (top / top.sum(1, keepdim=True)).expand(len(rows), -1, -1)
    x = torch.stack(rows)                                    # [秒, 桌, 4 種, 4 人]
    live = x[:, :, 3, 0] == 1
    return x[live].cpu(), first[live].cpu()


@torch.no_grad()
def games(path, mode, worlds, seed):
    """自己打自己：每秒記一次（評分, 比分, 剩幾秒），再補上下一球是誰進的、最後誰贏"""
    a = NetAgent(path, device=DEV)
    react, nk = body(a.info["cfg"])
    vf, vd = Net(BINS, a.info["width"], a.info.get("past", 0)).to(DEV).eval(), ValueDist(DEV)
    vf.load_state_dict(a.info["vf"])
    g = Game([mode] * worlds, DEV, seed)
    g.dly.fill_(react), g.nk.fill_(nk), g.vm.fill_(VMAX), g.vw.fill_(a.vw)
    g.reset(0.0, pair=1)
    rot, v, w = rotations(g.mode), torch.zeros(worlds, NP, DIM, device=DEV), torch.zeros(worlds, NP, DIM, device=DEV)
    use, cmd, rows = g.used.nonzero(as_tuple=True), torch.zeros(worlds, NP, 2, device=DEV), []
    for t in range(0, int((TIME_LIMIT_S + 1) * FPS), a.every):
        look(g, v)
        if t % FPS == 0:
            look(g, w, True)
            rows.append(torch.stack([vd.mean(vf(w[:, 0])), g.lost[:, 2].float(), g.lost[:, 0].float(), TIME_LIMIT_S - g.t.float() / FPS,
                                     (g.done == 0).float()], 1))
            if bool((g.done == 1).all()):
                break
        cmd[use] = a(v[use])
        g.cmd.copy_(rot_to_world(cmd, rot))
        g.advance(a.every)
    x = torch.stack(rows)                                    # [秒, 桌, (評分, 我進, 對手進, 剩幾秒, 還在打)]
    nxt = torch.zeros(x.shape[:2], device=DEV)
    for t in reversed(range(len(x) - 1)):
        up, down = x[t + 1, :, 1] > x[t, :, 1], x[t + 1, :, 2] > x[t, :, 2]
        nxt[t] = torch.where(up & ~down, 1.0, torch.where(down & ~up, -1.0, nxt[t + 1] * ~(up & down)))
    won = 0.5 + 0.5 * torch.sign(g.rew[:, 0])
    rate = g.lost.sum().item() / (g.t.sum().item() / FPS)
    on = x[..., 4] == 1
    return x[on].cpu(), nxt[on].cpu(), won.expand(len(x), -1)[on].cpu(), rate


def fit(value, nxt):
    """一個數字的邏輯迴歸：找出讓「說的機會」最符合「下一球是誰進的」的倍數"""
    m = nxt != 0
    v, y, k = value[m].double(), (nxt[m] > 0).double(), torch.tensor(1.0, dtype=torch.double)
    for _ in range(50):
        p = torch.sigmoid(k * v)
        k = k + ((y - p) * v).sum() / (p * (1 - p) * v * v).sum().clamp(min=1e-9)
    return k.item()


def report(p, won):
    for lo in (0, .2, .4, .6, .8):
        m = (p >= lo) & (p < lo + .2 + (lo == .8))
        if m.any():
            print(f"  說 {lo:.0%}～{lo + .2:.0%}：平均說 {p[m].mean():.1%}，實際 {won[m].mean():.1%}（{int(m.sum())} 個時刻）", flush=True)


def main():
    src, name = sys.argv[1], sys.argv[2]
    worlds = int(sys.argv[3]) if len(sys.argv) > 3 else 600
    info = torch.load(src, map_location="cpu", weights_only=False)
    info["chance"] = {}
    if info["cfg"].get("goal", 0) > 0:
        for mode in (0, 1):
            x, nxt, _, rate = games(src, mode, worlds, 5)
            cal = info["chance"][mode] = dict(k=fit(x[:, 0], nxt), rate=rate)
            x, _, won, _ = games(src, mode, worlds, 6)        # 另外打一批來檢查，不用同一批
            p = torch.tensor([chance(v, cal, int(a), int(b), s) for v, a, b, s in x[:, :4].tolist()])
            print(f"{MODE_NAMES[mode]}：倍數 {cal['k']:.2f}，每分鐘 {rate * 60:.1f} 球")
            report(p, won)
    if info["cfg"].get("goal_ffa", 0) > 0:
        x, first = games_ffa(src, worlds, 5)
        cal = info["chance"][MFFA] = fit_ffa(x[:, 0], x[:, 1], x[:, 2], first)
        x, first = games_ffa(src, worlds, 6)
        print(f"{MODE_NAMES[MFFA]}：評分倍數 {cal['k']:.2f}，每條命 {cal['life']:.2f}")
        report(ffa_chance(x[:, 0], x[:, 1], x[:, 2], cal)[:, 0], first[:, 0])
    out = ROOT / "models" / f"{name}.pt"
    info["source"] = str(src)
    torch.save(info, out)
    print("已放進", out.name)


if __name__ == "__main__":
    main()
