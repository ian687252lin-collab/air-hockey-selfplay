"""預判對手（實驗）：把「反應時間之前」的畫面推算到現在時，用自己的打法去猜別人這段時間會怎麼動。

平常的 look() 假設別人維持原來的速度。這裡改成：從反應時間之前的畫面複製一張想像的桌子，
自己照真的下過的命令走，別人照「換成我會怎麼打」走，走到現在，再看想像的桌子。
只用到 AI 看得到的東西：別人的命令、手歪多少、真正的反應時間都不知道，用看到的位置和猜的數字代替。

用法：python -m src.foresee 甲.pt@0 乙.pt@0 --samples 1 --worlds 500
"""
import argparse

import torch

from src.base import wp
from src.game import FPD, FPS, HIST, NB, NP, Game, State, rotations, seat_rot, zone_of
from src.match import DEV, NetAgent, make, play, record, show
from src.net import NACT, rot_to_world
from src.view import DIM, hide_mate, look

wp.set_module_options({"enable_backward": False, "max_unroll": 1})
BACK = 24                       # 往回抄幾格：猜的反應時間＋往回看 12 格都要夠


@wp.kernel
def k_rewind(s: State, h: State, tb: wp.array(dtype=int), seat: wp.array(dtype=int), fi: int, guess: int, nk: float, nk_b: float):
    """把真的桌子 tb[i] 在「seat[i] 看得到的最後一格」的樣子，抄到想像的桌子 i"""
    i = wp.tid()
    w = tb[i]
    k = seat[i]
    d = s.dly[w, k]
    f0 = (fi - d + 2 * HIST) % HIST
    mode = s.mode[w]
    h.mode[i] = mode
    for a in range(BACK):
        f = (f0 - a + HIST) % HIST
        p = (f - 1 + HIST) % HIST
        for b in range(NB):
            h.hbp[f, i, b] = s.hbp[f, w, b]
            h.hbv[f, i, b] = s.hbv[f, w, b]
            h.hbon[f, i, b] = s.hbon[f, w, b]
            h.hhold[f, i, b] = s.hhold[f, w, b]
        for j in range(NP):
            h.hmp[f, i, j] = s.hmp[f, w, j]
            if j == k:
                h.hmv[f, i, j] = s.hmv[f, w, j]
                h.hcmd[f, i, j] = s.hcmd[f, w, j]
            else:                                    # 別人的命令看不到，用看到的速度代替
                v = (s.hmp[f, w, j] - s.hmp[p, w, j]) * float(FPS)
                h.hmv[f, i, j] = v
                h.hcmd[f, i, j] = v
        h.hon[f, i] = s.hon[f, w]
        h.hlost[f, i] = s.hlost[f, w]
    for b in range(NB):
        h.bp[i, b] = h.hbp[f0, i, b]
        h.bv[i, b] = h.hbv[f0, i, b]
        h.bon[i, b] = h.hbon[f0, i, b]
        h.hold[i, b] = h.hhold[f0, i, b]
        h.side[i, b] = zone_of(h.hbp[f0, i, b], mode)
        h.touch[i, b] = -100000
    for j in range(NP):
        h.mp[i, j] = h.hmp[f0, i, j]
        h.mv[i, j] = h.hmv[f0, i, j]
        h.cmd[i, j] = h.hcmd[f0, i, j]
        h.mn[i, j] = wp.vec2(0.0, 0.0)
        h.end[i, j] = 0
        h.rew[i, j] = 0.0
        h.vm[i, j] = s.vm[w, k]
        h.nk[i, j] = nk_b
        h.dly[i, j] = guess
        if seat_rot(mode, j) == seat_rot(mode, k):   # 自己和隊友的反應時間是知道的
            h.dly[i, j] = d
            h.nk[i, j] = nk
    h.on[i] = h.hon[f0, i]
    h.lost[i] = h.hlost[f0, i]
    h.age[i] = wp.max(s.age[w] - d, 0)
    h.t[i] = wp.max(s.t[w] - d, 0)
    h.done[i] = 0


class Foresee:
    """包住一個 NetAgent。play() 看到 needs_game 就會把整桌比賽交進來；只會讀反應時間之前的畫面和自己下過的命令。
    guess = 猜別人的反應是幾格；samples = 想像幾次（1 次 = 別人選最想做的、手不歪；多次 = 照機率抽，最後把想法平均）；
    tell = 告訴網路自己的反應是幾格（0 = 完全相信想像的畫面）"""
    needs_game = True

    def __init__(self, agent, guess=6, samples=1, model=None, tell=0, nk_b=None):
        self.a, self.model, self.guess, self.samples, self.tell = agent, model or agent, guess, samples, tell
        self.nk_b = nk_b                                     # 猜對手的手有多歪（不給 = 和自己一樣）
        self.h = None

    @torch.no_grad()
    def __call__(self, g, w, k):
        """第 w 桌、第 k 個座位（都是一串）-> 自己視角的速度命令"""
        n, S = len(w), self.samples
        tb, seat = w.repeat_interleave(S), k.repeat_interleave(S)
        N = len(tb)
        d = int(g.dly[w[0], k[0]])
        assert d % FPD == 0 and bool((g.dly[w, k] == d).all()), "想像的桌子一次走一個決定，反應時間要是 4 格的倍數、而且都一樣"
        if self.h is None or self.h.W != N:
            self.h = Game([0] * N, g.device, 5)
            self.v = torch.zeros(N, NP, DIM, device=g.device)
            self.r = torch.arange(N, device=g.device)
        h = self.h
        nk = float(g.nk[w[0], k[0]])
        wp.launch(k_rewind, dim=N, inputs=[g.s, h.s, wp.from_torch(tb.int(), dtype=wp.int32), wp.from_torch(seat.int(), dtype=wp.int32),
                                           g.fi, self.guess, nk, nk if self.nk_b is None else self.nk_b], device=g.device)
        h.fi = (g.fi - d) % HIST
        rot = rotations(h.mode)
        used = h.on.bool()
        used[self.r, seat] = False                           # 自己不用猜
        ii = used.nonzero(as_tuple=True)
        wait = (d - g.age[tb]).clamp(min=0)                  # 剛開局：開局以前沒有真的走過
        for j in range(d // FPD):
            h.done.copy_((wait > j * FPD).int())
            look(h, self.v)
            cmd = torch.zeros(N, NP, 2, device=g.device)
            x = self.v[ii]
            o = self.model.pi.net(hide_mate(x) if self.model.blind else x).float()[..., :NACT]
            cmd[ii] = self.model.pi.command(o.argmax(-1) if S == 1 else self.model.pi.pick(o)).float()
            cmd = rot_to_world(cmd, rot)
            cmd[self.r, seat] = g.hcmd[(h.fi + 1) % HIST, tb, seat]        # 自己真的下過的命令
            h.cmd.copy_(cmd)
            if S == 1:                                       # 只想像一次：手不歪（看畫面時還是要告訴網路手會多歪）
                real = h.nk.clone()
                h.nk.fill_(0.0)
            h.advance()
            if S == 1:
                h.nk.copy_(real)
        h.done.fill_(0)
        h.dly[self.r, seat] = 0                              # 想像的桌子已經走到現在了
        look(h, self.v)
        x = self.v[self.r, seat]
        x[:, 6] = self.tell / 24.0                           # 告訴網路自己的反應是幾格
        o = self.a.pi.net(hide_mate(x) if self.a.blind else x).float()[..., :NACT]
        if S > 1:
            o = o.log_softmax(-1).view(n, S, -1).mean(1)
        return self.a.pi.command(o.argmax(-1)).float()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a"), p.add_argument("b")
    for n, d in (("mode", 0), ("worlds", 500), ("dly", 16), ("dly_b", 6), ("seed", 77), ("guess", 6), ("samples", 1), ("tell", 0)):
        p.add_argument("--" + n, type=int, default=d)
    p.add_argument("--model", default="", help="拿誰的打法來猜對手（不給 = 自己；給對手的檔案 = 完全猜對打法的上限）")
    p.add_argument("--off", action="store_true", help="不預判（對照組，設定都一樣）")
    p.add_argument("--max_s", type=float, default=0, help="每桌最多打幾秒（0 = 打完整場）；快速比較用")
    p.add_argument("--nk", type=float, default=None, help="自己的手有多歪（不給 = 正式的 0.28）")
    p.add_argument("--nk_b", type=float, default=None, help="對手的手有多歪（0 = 完全不歪；不給 = 正式的 0.28），AI 也知道")
    p.add_argument("--note", default="")
    q = p.parse_args()
    k = dict(mode=q.mode, worlds=q.worlds, dly=q.dly, dly_b=q.dly_b, seed=q.seed, max_s=q.max_s or None, nk=q.nk, nk_b=q.nk_b)
    a = NetAgent(q.a) if q.off else Foresee(NetAgent(q.a), q.guess, q.samples, NetAgent(q.model) if q.model else None, q.tell, q.nk_b)
    r = play(a, make(q.b), **k)
    print(show(r))
    if q.note:
        record(q.note, q.a, q.b, r, **k, foresee=None if q.off else dict(guess=q.guess, samples=q.samples, model=q.model, tell=q.tell))


if __name__ == "__main__":
    main()
