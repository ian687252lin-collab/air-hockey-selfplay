"""規則考官（不用學習，寫好的打法），三檔：
  追球    ：人往球的後面走，球在前面就打出去
  預判球路：看球接下來 1 秒會到哪，提早去擋；球慢下來再瞄準球門打
  往前試打：在心裡試 72 種動作和站位，每種都帶著手的誤差往後模擬 1.1 秒、試 32 次，
                前 12 名再各試 256 次，選平均最好的

考官和 AI 吃同一份「反應時間之前、重新走到現在」的畫面，也有同樣的手，所以不會偷看。
正式的 AI 出手時不做「往前試打」。
"""
import torch

from src.base import wp
from src.game import (AMAX, FRICTION, HOLD_COST, HOLD_S, MFFA, NB, NK, NOISE_TAU, NP, RB, RM, VMAX, clamp_zone, drive, half_x,
                      hit_mallet, hit_walls, mat32, mat42, to_ego, to_world, zone_of)
from src.view import BALL, BASE, ENT, SELF

wp.set_module_options({"enable_backward": False, "max_unroll": 1})
B0 = SELF + 3 * ENT


def parts(x):
    me, balls = x[:, :SELF], x[:, B0:BASE].view(len(x), NB, BALL)
    return me, x[:, SELF:B0].view(len(x), 3, ENT), balls


def go(me, target, speed=VMAX):
    """往目標走，快到時自動減速"""
    d = target - me[:, :2]
    L = d.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    return d / L * torch.minimum(torch.minimum(L * 14, (1.6 * AMAX * L).sqrt()), torch.as_tensor(speed, device=d.device))


def main_ball(balls):
    """最需要處理的球：會進自己球門的優先，其次離自己球門最近的"""
    p = balls[..., 1:3]
    danger = balls[..., 19] * 10 - (p[..., 0].abs() * 0.5 + p[..., 1] + 1) - 100 * (1 - balls[..., 0])
    return balls[torch.arange(len(balls), device=balls.device), danger.argmax(1)]


class Chase:
    """第一檔：追球"""

    def __call__(self, x):
        me, _, balls = parts(x)
        b = main_ball(balls)
        p = b[:, 1:3]
        home = torch.stack([p[:, 0] * 0.4, torch.full_like(p[:, 0], -0.8)], -1)
        ffa = me[:, 9 + MFFA] > 0
        reach = torch.where(ffa, p[:, 1] < -p[:, 0].abs() + 0.05, p[:, 1] < 0.05)
        behind = me[:, 1] < p[:, 1] - 0.04
        swing = go(me, p + torch.stack([torch.zeros_like(p[:, 0]), torch.full_like(p[:, 0], 0.1)], -1))
        round_ = go(me, p + torch.stack([torch.where(me[:, 0] > p[:, 0], 0.16, -0.16) * ~behind,
                                         torch.full_like(p[:, 0], -0.2)], -1))
        lined = behind & ((me[:, 0] - p[:, 0]).abs() < 0.07)
        return torch.where(reach[:, None], torch.where(lined[:, None], swing, round_), go(me, home))


@wp.func
def go_to(d: wp.vec2) -> wp.vec2:
    L = wp.max(wp.length(d), 1.0e-6)
    return d * (wp.min(wp.min(L * 14.0, wp.sqrt(1.6 * AMAX * L)), VMAX) / L)


@wp.func
def fold(x: float, lim: float) -> float:
    """碰牆反彈後的位置（直線近似）"""
    for i in range(3):
        if x > lim:
            x = 2.0 * lim - x
        if x < -lim:
            x = -2.0 * lim - x
    return x


AIMS = 16
HOMES = 7


@wp.func
def aim_point(mode: int, a: int) -> wp.vec3:
    """往前試打會多試的打法（瞄哪裡, 揮多遠）：球門兩角、正中間、打牆反彈（瞄鏡子裡的球門）；混戰是三個對手的球門。
    後 8 種和前 8 種瞄一樣的地方，但是用力打"""
    sg = 1.0 - 2.0 * float(a % 2)
    k = (a % 8) // 2
    power = wp.where(a >= 8, 0.35, 0.1)
    if mode == 2:
        if k == 0:
            return wp.vec3(sg, 0.0, power)
        if k == 1:
            return wp.vec3(sg, 0.1, power)
        if k == 2:
            return wp.vec3(sg, -0.1, power)
        return wp.vec3(sg * 0.08, 1.0, power)
    if k == 0:
        return wp.vec3(sg * 0.09, 1.0, power)
    if k == 1:
        return wp.vec3(sg * 0.02, 1.0, power)
    return wp.vec3(sg * (2.0 * (half_x(mode) - RB) + 0.1 * float(k - 2)), 1.0, power)


@wp.func
def home_point(a: int, d: wp.vec2) -> wp.vec2:
    """往前試打會多試的站位（球的左右位置 × 幾倍、離中線多遠）：靠後、靠前、跟球多一點、少一點"""
    if a == 0:
        return wp.vec2(0.3, -0.9)
    if a == 1:
        return wp.vec2(0.8, -0.8)
    if a == 2:
        return wp.vec2(0.1, -0.75)
    if a == 3:
        return wp.vec2(0.7, -0.5)
    if a == 4:
        return wp.vec2(0.4, -0.35)
    if a == 5:
        return wp.vec2(0.9, -0.3)
    return d


@wp.func
def predict_play(me: wp.vec2, p: wp.vec2, v: wp.vec2, mate: wp.vec2, mode: int, at: wp.vec3,
                 home: wp.vec2) -> wp.vec2:
    """第二檔「預判球路」的打法（自己視角，at = 瞄哪裡和揮多遠，home = 防守站哪裡）：找出趕得到的最早一點，從後面把球往對面打"""
    hx = half_x(mode) - RB
    hit = p
    found = int(0)
    later = p
    for i in range(7):
        t = 0.05 * float(i) + 0.02 * float(i * i)          # 0～1.02 秒
        q = wp.vec2(fold(p[0] + v[0] * t, hx), fold(p[1] + v[1] * t, 1.0 - RB))
        edge = 0.0
        if mode == 2:
            edge = 0.08 - wp.abs(q[0])
        if i == 3:
            later = q
        if found == 0 and q[1] < edge and wp.length(q - me) < 0.8 * VMAX * t + 0.14:
            found = 1
            hit = q
    if found == 0 or wp.length(mate - hit) < wp.length(me - hit) - 0.03:
        return go_to(wp.vec2(later[0] * home[0], home[1]) - me)
    aim = wp.normalize(wp.vec2(at[0], at[1]) - hit)
    rel = me - hit
    along = wp.dot(rel, aim)
    side = wp.abs(rel[0] * aim[1] - rel[1] * aim[0])
    if along < -0.05 and side < 0.05:
        return go_to(hit + aim * at[2] - me)
    if v[1] < -0.7:
        return go_to(hit + wp.vec2(0.0, -0.05) - me)       # 球很快：先擋下來
    dx = 0.0
    if along > -0.05:
        dx = -0.14
        if rel[0] > 0.0:
            dx = 0.14
    return go_to(hit - aim * 0.2 + wp.vec2(dx, 0.0) - me)


@wp.func
def lowest(p: mat32, live: wp.vec3i, r: int) -> int:
    """離這個方向的球門最近的球"""
    bi = int(0)
    low = float(99.0)
    for b in range(NB):
        if live[b] == 1:
            y = to_ego(p[b], r)[1]
            if y < low:
                low = y
                bi = b
    return bi


@wp.kernel
def k_predict(x: wp.array2d(dtype=float), out: wp.array(dtype=wp.vec2)):
    i = wp.tid()
    mode = int(wp.where(x[i, 11] > 0.5, 2, wp.where(x[i, 10] > 0.5, 1, 0)))
    p = mat32()
    u = mat32()
    live = wp.vec3i(0, 0, 0)
    for b in range(NB):
        o = B0 + b * BALL
        if x[i, o] > 0.5:
            live[b] = 1
            p[b] = wp.vec2(x[i, o + 1], x[i, o + 2])
            u[b] = wp.vec2(x[i, o + 3], x[i, o + 4])
    mate = wp.vec2(99.0, 99.0)
    for j in range(3):
        o = SELF + j * ENT
        if x[i, o] * x[i, o + 1] > 0.5:
            mate = wp.vec2(x[i, o + 4], x[i, o + 5])
    bi = lowest(p, live, 0)
    out[i] = predict_play(wp.vec2(x[i, 0], x[i, 1]), p[bi], u[bi], mate, mode, wp.vec3(0.0, 1.0, 0.1), wp.vec2(0.4, -0.8))


class Predict:
    """第二檔：預判球路"""

    def __call__(self, x):
        out = torch.zeros(len(x), 2, device=x.device)
        wp.launch(k_predict, dim=len(x), inputs=[wp.from_torch(x.contiguous(), dtype=wp.float32),
                                                 wp.from_torch(out, dtype=wp.vec2)], device=str(x.device))
        return out


@wp.kernel
def k_try(x: wp.array2d(dtype=float), ndir: int, frames: int, out: wp.array2d(dtype=float),
          cmds: wp.array2d(dtype=wp.vec2), seed: int, reps: int, wt: wp.vec4, home: wp.vec2, lag: int, acts: wp.array2d(dtype=int)):
    i, slot, rr = wp.tid()               # 第 i 個選手、第 slot 格、第 rr 次（全部同時試）
    c = acts[i, slot]                    # 這一格試第幾種動作
    rng = wp.rand_init(seed, i * 64 + rr)  # 同一次裡，每種動作遇到的「手歪掉」都一樣，才比得公平
    nk = x[i, 7] / 4.0
    mn = mat42()                         # 每個人的手現在歪多少
    for j in range(NP):
        mn[j] = wp.vec2(wp.randn(rng), wp.randn(rng))
    age = wp.vec3(0.0, 0.0, 0.0)         # 球在同一邊待了幾秒
    side = wp.vec3i(-1, -1, -1)
    mode = 0
    if x[i, 10] > 0.5:
        mode = 1
    if x[i, 11] > 0.5:
        mode = 2
    me0 = wp.vec2(x[i, 0], x[i, 1])
    v0 = wp.vec2(x[i, 2], x[i, 3])
    q0 = mat42()                         # 0 = 自己，1～3 = 別人（全部是自己視角）
    w0 = mat42()
    rot = wp.vec4i(0, 2, 2, 2)
    on = wp.vec4i(1, 0, 0, 0)
    mate_d = float(99.0)
    p0 = mat32()
    u0 = mat32()
    live0 = wp.vec3i(0, 0, 0)
    near = float(99.0)
    for b in range(NB):
        o = B0 + b * BALL
        if x[i, o] > 0.5:
            live0[b] = 1
            p0[b] = wp.vec2(x[i, o + 1], x[i, o + 2])
            u0[b] = wp.vec2(x[i, o + 3], x[i, o + 4])
            age[b] = x[i, o + 24] * HOLD_S
            side[b] = zone_of(p0[b], mode)
    mask = int(5)
    if mode == 2:
        mask = 1
    for j in range(3):
        o = SELF + j * ENT
        if x[i, o] > 0.5:
            on[j + 1] = 1
            q0[j + 1] = wp.vec2(x[i, o + 4], x[i, o + 5])
            w0[j + 1] = wp.vec2(x[i, o + 6], x[i, o + 7])
            r = 0
            if x[i, o + 9] > 0.5:
                r = 1
            if x[i, o + 10] > 0.5:
                r = 2
            if x[i, o + 11] > 0.5:
                r = 3
            rot[j + 1] = r
            if mode == 2:
                mask = mask | (1 << r)
            if r == 0:
                mate_d = wp.length(q0[j + 1] - p0[0])
    follow = 1.0                         # 隊友離球比較近時，自己偏向防守
    if mate_d < wp.length(me0 - p0[0]):
        follow = 4.0
    gain = 1.0
    if mode == 2:
        gain = 0.4                       # 混戰：讓一個對手失分，好處只有一部分是自己的
    h = 1.0 / 90.0
    rho = wp.exp(-h / NOISE_TAU)
    rho_n = wp.sqrt(1.0 - rho * rho)
    cmd = wp.vec2(0.0, 0.0)
    hold = 0.0
    at0 = wp.vec3(0.0, 1.0, 0.1)
    home0 = home
    if c > ndir * 6 and c <= ndir * 6 + AIMS:
        at0 = aim_point(mode, c - ndir * 6 - 1)
    if c > ndir * 6 + AIMS:
        home0 = home_point(c - ndir * 6 - AIMS - 1, home)
        if c == ndir * 6 + AIMS + HOMES:
            hold = 0.11                              # 最後一種：先原地不動
    if c > 0 and c <= ndir * 6:
        a = 6.2831853 * float((c - 1) / 6) / float(ndir)
        k = (c - 1) % 6
        sp = VMAX
        if k % 3 == 1:
            sp = 0.6 * VMAX
        if k % 3 == 2:
            sp = 0.3 * VMAX
        hold = 0.11
        if k >= 3:
            hold = 0.25
        cmd = wp.vec2(wp.cos(a), wp.sin(a)) * sp
    q = mat42()
    w = mat42()
    plan = mat42()                       # 別人現在照著走的打法：每 lag 步才重想一次，代表他們的反應時間
    p = mat32()
    u = mat32()
    live = wp.vec3i(live0[0], live0[1], live0[2])
    for j in range(NP):
        q[j] = q0[j]
        w[j] = w0[j]
    w[0] = v0
    q[0] = me0
    for b in range(NB):
        p[b] = p0[b]
        u[b] = u0[b]
    score = float(0.0)
    for f in range(frames):
        tm = float(f) * h
        for j in range(NP):
            if on[j] == 1:
                old = q[j]
                r = rot[j]
                bi = lowest(p, live, r)
                mate = wp.vec2(99.0, 99.0)
                for jj in range(NP):
                    if jj != j and on[jj] == 1 and rot[jj] == r:
                        mate = to_ego(q[jj], r)
                at = wp.vec3(0.0, 1.0, 0.1)
                hm = wp.vec2(0.4, -0.8)
                if j == 0:
                    at = at0
                    hm = home0
                if j == 0 or f % lag == 0:
                    plan[j] = to_world(predict_play(to_ego(q[j], r), to_ego(p[bi], r), to_ego(u[bi], r), mate, mode, at, hm), r)
                want = plan[j]
                if j == 0:
                    if f == 0 and hold == 0.0:
                        cmd = want
                    if tm < hold:
                        want = cmd
                elif f < lag:
                    want = w[j]                  # 別人一開始先照原來的速度
                L = wp.length(want)
                if L > VMAX:
                    want = want * (VMAX / L)
                vj = drive(w[j], want, h)
                w[j] = vj
                nkj = NK
                if j == 0:
                    nkj = nk
                mn[j] = mn[j] * rho + wp.vec2(wp.randn(rng), wp.randn(rng)) * rho_n
                real = vj + mn[j] * (wp.length(vj) * nkj)
                nq = to_world(clamp_zone(to_ego(q[j] + real * h, rot[j]), mode), rot[j])
                q[j] = nq
                for b in range(NB):
                    if live[b] == 1:
                        if wp.length(p[b] - nq) < RB + RM:
                            pp, uu = hit_mallet(p[b], u[b], nq, (nq - old) / h)
                            p[b] = pp
                            u[b] = uu
        for b in range(NB):
            if live[b] == 1:
                vb = u[b] * (1.0 - FRICTION * h)
                pp, uu, g = hit_walls(p[b] + vb * h, vb, mode, mask, x[i, 17])
                p[b] = pp
                u[b] = uu
                if g >= 0:
                    live[b] = 0
                    z = 1.0 - 0.3 * float(f) / float(frames)
                    if g == 0:
                        score -= 1.2 * z
                    else:
                        score += z * gain
                else:
                    zb = zone_of(pp, mode)
                    if zb != side[b]:
                        side[b] = zb
                        age[b] = 0.0
                    age[b] = age[b] + h
                    if age[b] > HOLD_S:              # 超過 7 秒，球要給對手
                        live[b] = 0
                        cost = wt[2]
                        if mode >= HOLD_COST:
                            cost = 1.0               # 這種玩法滿 7 秒算被進一球
                        if zb == 0:
                            score -= cost
                        else:
                            score += cost * gain
    # 時間到之後：沒人碰的話會不會進
    for b in range(NB):
        if live[b] == 1:
            g2 = int(-1)
            pp = p[b]
            uu = u[b]
            for f in range(45):
                if g2 < 0:
                    uu = uu * (1.0 - FRICTION * 0.0166)
                    pp, uu, g2 = hit_walls(pp + uu * 0.0166, uu, mode, mask, x[i, 17])
            if g2 == 0:
                score -= 0.6
            if g2 > 0:
                score += 0.4 * gain
            score += wt[1] * (0.05 * p[b][1] + 0.03 * u[b][1])
            if side[b] == 0:
                score -= wt[3] * age[b] / HOLD_S      # 球在自己這邊越久越不好
    score -= wt[0] * follow * wp.length(q[0] - wp.vec2(p[0][0] * home[0], home[1]))
    wp.atomic_add(out, i, slot, score)
    if rr == 0:
        cmds[i, slot] = cmd


class LookAhead:
    """第三檔：往前試打。ndir = 試幾個方向；設定用 src.tune_examiner 挑的，只和另外兩檔考官比，沒看 AI 的成績"""

    def __init__(self, ndir=8, frames=100, reps=32, margin=0.03, wt=(0.02, 1.0, 0.3, 1.0), home=(0.5, -0.6), lag=18, top=12, reps2=256):
        """margin：平均要比「照預判打」好多少才改；wt：回防、球的位置和速度、超過 7 秒、球留在自己這邊；
        home：防守時站哪裡（球的左右位置 × 幾倍、離中線多遠）；lag：模擬裡別人每幾步（1/90 秒）重想一次；
        top、reps2：第一輪每種動作試 reps 次，前 top 名再試 reps2 次（0 = 只試一輪）"""
        self.ndir, self.frames, self.reps, self.margin, self.wt, self.seed = ndir, frames, reps, margin, wt, 0
        self.home, self.lag, self.top, self.reps2 = home, lag, top, reps2

    def trial(self, x, acts, reps):
        """每個選手試 acts 裡的動作各 reps 次，回傳平均分數和各動作現在要下的命令"""
        n, k, dev = *acts.shape, x.device
        self.seed += 1
        score, cmds = torch.zeros(n, k, device=dev), torch.zeros(n, k, 2, device=dev)
        wp.launch(k_try, dim=(n, k, reps), inputs=[wp.from_torch(x.contiguous(), dtype=wp.float32), self.ndir, self.frames,
                                                   wp.from_torch(score, dtype=wp.float32), wp.from_torch(cmds, dtype=wp.vec2),
                                                   self.seed, reps, wp.vec4(*self.wt), wp.vec2(*self.home), self.lag,
                                                   wp.from_torch(acts.int().contiguous(), dtype=wp.int32)], device=str(dev))
        return score / reps + self.margin * (acts == 0), cmds

    def __call__(self, x):
        if len(x) > 600:                                          # 一次算太多，Windows 會以為顯示卡當掉；分批算
            return torch.cat([self(z) for z in x.split(600)])
        n = torch.arange(len(x), device=x.device)
        acts = torch.arange(1 + self.ndir * 6 + AIMS + HOMES, device=x.device).expand(len(x), -1)
        score, cmds = self.trial(x, acts, self.reps)
        if self.top:
            score[:, 0] += 100.0                                  # 「照預判打」一定留到第二輪
            acts = acts.gather(1, score.topk(self.top, 1)[1])
            score, cmds = self.trial(x, acts, self.reps2)
        return cmds[n, score.argmax(1)]


EXAMINERS = {"追球": Chase, "預判": Predict, "試打": LookAhead}
assert BASE == B0 + NB * BALL
