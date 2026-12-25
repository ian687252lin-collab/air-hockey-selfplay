"""上限實驗：如果 AI 每次決定前都能「往前試打」再選，最多能比現在好多少？（決定要不要在訓練時加往前試打；出手時不會用）

用法：python -m src.lookahead_gain runs/名稱/final.pt --dly_b 6 --states 1000
做法：1 對 1 自己打自己，隨機取一些局面；每個局面試「AI 自己最想做的」和另外幾個動作，各複製很多份、兩邊照原本的打法打 1.3 秒，
     分數 = 進球減失球 ＋ 評分網路估的之後。一半的份數用來挑最好的動作，另一半量它比 AI 原本的動作多幾球（分開才不會高估）。
     每一份都從「AI 看得到的最後一格」（反應時間之前）開始，這段時間對手怎麼動、手歪多少都重新抽，所以只用到 AI 看得到的資訊。
     加 --peek 改成直接從真正的現況開始（偷看，等於反應時間變成 0），用來看偷看值多少。
     每次決定多 0.002 球大約等於每分鐘多 1.9 球。（12/25 更正：慢打快時兩邊每分鐘一共只進約 2.1 球、淨輸 1.2 球，
     所以拿 0.002 當「值不值得做」的門檻太高，全部補平也達不到；要換算成每 10 球進幾球來看。）
"""
import argparse

import torch

from src.game import HIST, NP, VMAX, Game, rotations
from src.match import DEV, NetAgent
from src.net import BINS, Net, ValueDist, rot_to_world
from src.train import NK
from src.view import DIM, look


def copies(g, idx):
    """把 g 的第 idx 桌複製成新的一批（歷史畫面也一起）"""
    h = Game(g.mode[idx].cpu(), g.device, int(torch.randint(1, 10**6, ())))
    for n, t in g.x.items():
        h.x[n].copy_(t[:, idx] if n[0] == "h" and n[1:] in g.x and len(t) == HIST else t[idx])
    h.fi = g.fi
    return h


class Players:
    """1 對 1 的兩個人都用同一個 AI，每次選最想做的動作"""

    def __init__(self, path):
        self.a = NetAgent(path, temp=0.0)
        self.vf, self.vd = Net(BINS, self.a.info["width"], self.a.info.get("past", 0)).to(DEV).eval(), ValueDist(DEV)
        self.vf.load_state_dict(self.a.info["vf"])
        self.goal = self.a.info["cfg"].get("goal") or 1.0

    def logits(self, g):
        v = look(g, torch.zeros(g.W, NP, DIM, device=DEV))[:, :2]
        return self.a.pi.net(v.reshape(-1, DIM)).float().view(g.W, 2, -1)

    def move(self, g, act):
        """act [桌, 2] 是兩個人選的動作編號"""
        w = torch.zeros(g.W, NP, 2, device=DEV)
        w[:, :2] = self.a.pi.command(act)
        g.cmd.copy_(rot_to_world(w, rotations(g.mode)))
        g.advance()

    def worth(self, g):
        """下面那個人（座位 0）之後還會淨贏幾球：評分網路估的，換算成球數"""
        y = look(g, torch.zeros(g.W, NP, DIM, device=DEV), True)[:, 0]
        return self.vd.mean(self.vf(y)) / self.goal * (g.done == 0)


@torch.no_grad()
def situations(p, n, dly, dly_b, seed=3):
    g = Game([0] * n, DEV, seed)
    torch.manual_seed(seed)
    g.nk.fill_(NK), g.vm.fill_(VMAX), g.dly.fill_(dly_b)
    g.dly[:, 0] = dly
    g.reset(1.0)
    for _ in range(300):                                     # 先打 20 秒，局面才像真的比賽
        p.move(g, p.logits(g).argmax(-1))
        g.reset(1.0, only_done=True)
    return g


@torch.no_grad()
def scores(p, g, idx, first, steps, lead=0):
    """第 idx 桌先照平常打 lead 次決定（下面那個人還看不到這段），再做 first，之後兩邊照平常打：淨贏幾球"""
    h = copies(g, idx)
    for _ in range(lead):
        p.move(h, p.logits(h).argmax(-1))
    had = h.lost.clone()
    for t in range(steps):
        act = p.logits(h).argmax(-1)
        if t == 0:
            act[:, 0] = first
        p.move(h, act)
    d = (h.lost - had).float()
    return d[:, 2] - d[:, 0] + p.worth(h)


@torch.no_grad()
def run(path, n=1000, tries=16, reps=128, dly=16, dly_b=6, steps=20, peek=False, chunk=32768):
    p = Players(path)
    g = situations(p, n, dly, dly_b)
    lead = 0 if peek else dly // 4
    h = copies(g, torch.arange(n, device=DEV))
    for _ in range(lead):
        p.move(h, p.logits(h).argmax(-1))
    o = p.logits(h)[:, 0]                                    # 下面那個人這時看到的，每一份都一樣（還看不到重新抽的那段）
    top = o.topk(tries // 2, -1)[1]                          # 第 0 個是 AI 原本的選擇；一半試它也覺得不錯的、一半隨便試
    acts = torch.cat([top, torch.randint(0, o.shape[1], (n, tries - tries // 2), device=DEV)], 1)
    s, a = torch.arange(n, device=DEV)[:, None, None], torch.arange(tries, device=DEV)[None, :, None]
    s, a = (z.expand(n, tries, reps).flatten() for z in (s, a))
    out = torch.cat([scores(p, g, s[i:i + chunk], acts[s[i:i + chunk], a[i:i + chunk]], steps, lead) for i in range(0, len(s), chunk)])
    return out.view(n, tries, reps), (g.done == 0)


def summary(x, live):
    """x [局面, 動作, 份] -> 每個局面多幾球的平均和誤差；挑和量用不同的份數"""
    x = x[live]
    half = x.shape[2] // 2
    gain = 0
    for pick, test in ((x[..., :half], x[..., half:]), (x[..., half:], x[..., :half])):
        best = pick.mean(2).argmax(1, keepdim=True)
        m = test.mean(2)
        gain = gain + (m.gather(1, best) - m[:, :1])[:, 0] / 2
    return gain, 1.96 * gain.std().item() / len(gain) ** 0.5


def main():
    q = argparse.ArgumentParser()
    q.add_argument("path"), q.add_argument("--states", type=int, default=1000), q.add_argument("--reps", type=int, default=128)
    q.add_argument("--tries", type=int, default=16), q.add_argument("--dly", type=int, default=16), q.add_argument("--dly_b", type=int, default=6)
    q.add_argument("--peek", action="store_true")
    c = q.parse_args()
    x, live = run(c.path, c.states, c.tries, c.reps, c.dly, c.dly_b, peek=c.peek)
    gain, e = summary(x, live)
    print(f"{c.path}，反應 {c.dly / 60:.3f} 秒打 {c.dly_b / 60:.3f} 秒的自己；{int(live.sum())} 個局面、{c.tries} 個動作、各 {c.reps} 份{'；偷看現況' if c.peek else ''}")
    print(f"往前試打再選，每次決定多 {gain.mean():.4f}（±{e:.4f}）球，約每分鐘 {gain.mean() * 900:.1f}（±{e * 900:.1f}）球")
    print(f"多最多的一成局面佔全部的 {gain.sort(descending=True)[0][:len(gain) // 10].sum() / gain.sum():.0%}；"
          f"同一個動作重複試的雜訊（標準差）{x[live].std(2).mean():.3f} 球")


if __name__ == "__main__":
    main()
