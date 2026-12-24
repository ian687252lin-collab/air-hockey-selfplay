"""上限實驗：球在自己這邊、慢慢滾的時候，如果每次都用「電腦搜出來最好的揮擊」，成功率能比現在高幾倍？

用法：python -m src.attack_limit runs/甲/final.pt runs/乙/final.pt --states 200 --plans 384
做法：甲（反應 0.267 秒）對乙（0.1 秒）打一陣子，挑出球在甲這邊、速度慢的局面。每個局面試很多種「先走到球後面、再往某個方向全速揮」，
     每種複製幾份、兩邊照原本的打法接著打 2 秒，分數 = 進球減失球。先粗選，再用新的份數細選，最後用另一半沒看過的份數量成績（才不會高估）。
     搜尋時從真正的現況開始、也知道乙會怎麼守，所以是「上限」，不是做得到的成績。
"""
import argparse
import math

import torch

from src.game import NP, VMAX, Game, rotations
from src.lookahead_gain import copies
from src.match import DEV, NetAgent
from src.net import rot_to_world
from src.train import NK
from src.view import DIM, look

STEP = 4 / 60


class Two:
    def __init__(self, a, b):
        self.a, self.b = NetAgent(a, temp=0.0), NetAgent(b, temp=0.0)

    def cmd(self, g):
        v = look(g, torch.zeros(g.W, NP, DIM, device=DEV))
        c = torch.zeros(g.W, NP, 2, device=DEV)
        c[:, 0], c[:, 1] = self.a(v[:, 0]), self.b(v[:, 1])
        return rot_to_world(c, rotations(g.mode))


@torch.no_grad()
def situations(p, n, seed=3):
    """甲坐下面。回傳一批局面，和哪幾桌「球在甲這邊、每秒不到 1 公尺」"""
    g = Game([0] * n, DEV, seed)
    torch.manual_seed(seed)
    g.nk.fill_(NK), g.vm.fill_(VMAX), g.dly.fill_(6)
    g.dly[:, 0] = 16
    g.reset(1.0)
    for _ in range(300):
        g.cmd.copy_(p.cmd(g)), g.advance(), g.reset(1.0, only_done=True)
    ok = (g.bp[:, 0, 1] < -0.1) & (g.bv[:, 0].norm(dim=-1) < 1.0) & (g.bon[:, 0] == 1) & (g.age > 60)
    return g, ok.nonzero()[:, 0]


def swings(n, seed=11):
    """隨機的揮擊：等幾步、方向、從球後面多遠開始、走幾步過去、揮幾步、左右偏多少"""
    r = torch.Generator(DEV).manual_seed(seed)
    u = lambda: torch.rand(n, device=DEV, generator=r)
    return dict(wait=(u() * 4).long(), ang=(0.08 + 0.84 * u()) * math.pi, back=0.09 + 0.25 * u(), go=2 + (u() * 5).long(), hit=2 + (u() * 3).long(),
                off=(u() - 0.5) * 0.12)


@torch.no_grad()
def tries(p, g, idx, s, own, steps=30):
    """第 idx 桌用揮擊 s（own 的那幾份照甲原本的打法）：回傳（甲進幾球, 甲被進幾球）"""
    h = copies(g, idx)
    d = torch.stack([s["ang"].cos(), s["ang"].sin()], -1)
    side = torch.stack([-d[:, 1], d[:, 0]], -1)
    had = h.goals.clone()
    end = s["wait"] + s["go"]
    for t in range(steps):
        c = p.cmd(h)
        ball = h.bp[:, 0] + h.bv[:, 0] * ((end - t).clamp(min=0) * STEP)[:, None]        # 揮的時候球大概在哪
        spot = ball - d * s["back"][:, None] + side * s["off"][:, None]
        walk = (spot - h.mp[:, 0]) / ((end - t).clamp(min=1) * STEP)[:, None]
        walk = walk * (VMAX / walk.norm(dim=-1, keepdim=True).clamp(min=VMAX))
        mine = torch.where((t < s["wait"])[:, None], torch.zeros_like(walk), torch.where((t < end)[:, None], walk, d * VMAX))
        use = ~own & (t < end + s["hit"])
        c[:, 0] = torch.where(use[:, None], mine, c[:, 0])
        h.cmd.copy_(c), h.advance()
    k = (h.goals - had).float()
    return k[:, 2], k[:, 0]


def main():
    q = argparse.ArgumentParser()
    q.add_argument("a"), q.add_argument("b")
    for n, d in (("states", 200), ("plans", 384), ("rough", 12), ("keep", 12), ("fine", 128), ("chunk", 32768)):
        q.add_argument("--" + n, type=int, default=d)
    c = q.parse_args()
    p = Two(c.a, c.b)
    g, ok = situations(p, c.states * 16)
    ok = ok[:c.states]
    n = len(ok)

    def batch(st, plan, reps):
        """st、plan [m]：每對試 reps 份 -> 進球、失球 [m, reps]"""
        i, k = st.repeat_interleave(reps), plan.repeat_interleave(reps)
        out = []
        for a in range(0, len(i), c.chunk):
            ii, kk = i[a:a + c.chunk], k[a:a + c.chunk]
            s = {x: y[(ii * c.plans + kk.clamp(min=0))] for x, y in S.items()}
            out.append(torch.stack(tries(p, g, ok[ii], s, kk < 0), -1))
        return torch.cat(out).view(len(st), reps, 2)
    S = swings(n * c.plans)
    st = torch.arange(n, device=DEV)
    rough = batch(st.repeat_interleave(c.plans), torch.arange(c.plans, device=DEV).repeat(n), c.rough)
    net = (rough[..., 0] - rough[..., 1]).mean(1).view(n, c.plans)
    top = net.topk(c.keep, -1)[1]
    fine = batch(st.repeat_interleave(c.keep), top.flatten(), c.fine).view(n, c.keep, c.fine, 2)
    base = batch(st, torch.full((n,), -1, device=DEV), c.fine * 2)
    half = c.fine // 2
    best = (fine[:, :, :half, 0] - fine[:, :, :half, 1]).mean(2).argmax(1)
    test = fine[st, best, half:]                                     # 沒看過的那一半
    say = lambda x: f"進球 {x[..., 0].mean():.1%}、失球 {x[..., 1].mean():.1%}（局面之間的誤差 ±{1.96 * x[..., 0].mean(1).std() / n ** 0.5:.1%}／±{1.96 * x[..., 1].mean(1).std() / n ** 0.5:.1%}）"
    print(f"{c.a} 對 {c.b}：{n} 個「球在自己這邊、慢慢滾」的局面，之後 2 秒")
    print("照原本的打法：" + say(base))
    print("每個局面用搜到最好的揮擊：" + say(test))
    print(f"隨便揮（全部揮擊平均）：進球 {rough[..., 0].mean():.1%}、失球 {rough[..., 1].mean():.1%}")
    use = torch.where(((test[..., 0] - test[..., 1]).mean(1) > (base[..., 0] - base[..., 1]).mean(1))[:, None, None], 1, 0)
    print(f"揮擊比原本打法好的局面：{use.float().mean():.0%}")


if __name__ == "__main__":
    main()
