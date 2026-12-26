"""AI 看到的畫面。

每個座位只拿得到「反應時間之前」的畫面；程式先用同一份規則把那個畫面重新走到現在
（自己的擊球器照記得的命令走，別人假設照原來的速度走），再算「沒人碰的話，球接下來 1 秒會到哪」。
真實的現況只有 privileged=1（訓練時的評分網路）看得到。
每個座位的 vw 可以打開兩個選項（12/27 加的，預設都關，舊的 AI 照舊）：1 = 推算時也算隊友互相推擠；2 = 2 對 2 的隊友即時溝通，
隊友這段時間真正走到哪、現在正要往哪動，直接知道，不用猜。對手和球還是只有反應時間以前的。
"""
import torch

from src.base import wp
from src.game import (FPS, H, HIST, HOLD_S, MFFA, NB, NP, RB, RM, SUB, FRICTION, LIVES, TIME_LIMIT_S, VMAX,
                      WIN_GOALS, Game, State, clamp_zone, drive, goal_half, hit_balls, hit_mallet, hit_walls, mat32,
                      mat42, open_goals, seat_rot, seat_used, to_ego, to_world,
                      zone_of)

wp.set_module_options({"enable_backward": False, "max_unroll": 1})

SELF, ENT, BALL, NPATH = 22, 17, 25, 6
BASE = SELF + 3 * ENT + NB * BALL
# 沒推算過的舊畫面，放在最後面（舊的 AI 不看這一段）：每個人 8 個數字、每顆球 8 個數字
ENT2, BALL2 = 8, 8
DIM = BASE + 3 * ENT2 + NB * BALL2
PAST = 4                       # 反應時間之前，再往回看 4、8、12 格
FUT_SUB = 3                    # 往後看 1 秒時每格算幾小步；要和規則的 SUB 一樣，不然撞牆後會慢慢偏掉
OLD_FLAG = 20                  # 評分網路專用的兩格：對手是不是舊版、那個舊版有多難打
_path = wp.types.vector(length=NPATH, dtype=int)
PATH_FRAMES = _path(6, 12, 20, 30, 44, 60)


@wp.kernel
def k_view(s: State, fi: int, privileged: int, out: wp.array3d(dtype=float)):
    w, k = wp.tid()
    for i in range(DIM):
        out[w, k, i] = 0.0
    mode = s.mode[w]
    if not seat_used(mode, k):
        return
    delay = s.dly[w, k]
    if privileged == 1:
        delay = 0
    f0 = (fi - delay + 2 * HIST) % HIST
    f1 = (f0 - 1 + HIST) % HIST
    on = s.hon[f0, w]
    if on[k] == 0:
        return
    lost = s.hlost[f0, w]
    rot = seat_rot(mode, k)
    mask = open_goals(mode, on)

    # ---- 反應時間之前的畫面 ----
    bp = mat32()
    bv = mat32()
    m = mat42()
    mv = mat42()
    alive = wp.vec3i(0, 0, 0)
    gone = wp.vec3i(-1, -1, -1)
    for b in range(NB):
        bp[b] = s.hbp[f0, w, b]
        bv[b] = s.hbv[f0, w, b]
        alive[b] = s.hbon[f0, w, b]
    for j in range(NP):
        m[j] = s.hmp[f0, w, j]
        mv[j] = (m[j] - s.hmp[f1, w, j]) * float(FPS)
    mine = s.hmv[f0, w, k]
    push = mode == 1 and (s.vw[w, k] & 1) == 1
    talk = mode == 1 and (s.vw[w, k] & 2) == 2 and privileged == 0
    pal = k ^ 1                                      # 2 對 2 的隊友

    # ---- 重新走到現在 ----
    skip = wp.max(delay - s.age[w], 0)               # 剛開局：開局以前沒有真的走過，不用補走
    for f in range(skip, delay):
        c = s.hcmd[(f0 + 1 + f) % HIST, w, k]
        L = wp.length(c)
        if L > s.vm[w, k]:
            c = c * (s.vm[w, k] / L)
        for sub in range(SUB):
            old = mat42()
            for j in range(NP):
                old[j] = m[j]
                if on[j] == 1:
                    r = seat_rot(mode, j)
                    if j == k:
                        mine = drive(mine, c, H)
                        m[j] = to_world(clamp_zone(to_ego(m[j] + mine * H, r), mode), r)
                    elif talk and j == pal:          # 每格只記一次位置，中間的小步照直線走
                        q0 = s.hmp[(f0 + f) % HIST, w, j]
                        m[j] = q0 + (s.hmp[(f0 + 1 + f) % HIST, w, j] - q0) * (float(sub + 1) / float(SUB))
                    else:
                        m[j] = to_world(clamp_zone(to_ego(m[j] + mv[j] * H, r), mode), r)
            if push:                                 # 同 src/game.py：兩個隊友疊在一起時各讓一半；隊友的位置是真的，就只有自己讓
                for a in range(2):
                    i = 2 * a
                    d = m[i] - m[i + 1]
                    L = wp.length(d)
                    if on[i] == 1 and on[i + 1] == 1 and L < 2.0 * RM:
                        n = wp.vec2(1.0, 0.0)
                        if L > 1.0e-6:
                            n = d / L
                        if talk and i == 2 * (k // 2):
                            away = wp.where(k == i, 2.0 * RM - L, L - 2.0 * RM)
                            m[k] = to_world(clamp_zone(to_ego(m[k] + n * away, i), mode), i)
                        else:
                            m[i] = to_world(clamp_zone(to_ego(m[i] + n * (RM - 0.5 * L), i), mode), i)
                            m[i + 1] = to_world(clamp_zone(to_ego(m[i + 1] - n * (RM - 0.5 * L), i), mode), i)
            for a in range(NB):
                for b in range(a):
                    if alive[a] == 1 and alive[b] == 1:
                        pa, va, pb, vb = hit_balls(bp[a], bv[a], bp[b], bv[b])
                        bp[a] = pa
                        bv[a] = va
                        bp[b] = pb
                        bv[b] = vb
            for b in range(NB):
                if alive[b] == 1 and gone[b] < 0:
                    v = bv[b] * (1.0 - FRICTION * H)
                    p = bp[b] + v * H
                    for j in range(NP):
                        if on[j] == 1:
                            q = m[j]
                            if wp.length(p - q) < RB + RM:
                                p, v = hit_mallet(p, v, q, (q - old[j]) / H)
                    p, v, g = hit_walls(p, v, mode, mask, goal_half(mode))
                    bp[b] = p
                    bv[b] = v
                    if g >= 0:
                        gone[b] = g

    if talk and on[pal] == 1:                        # 隊友現在真正的速度
        mv[pal] = (s.hmp[fi, w, pal] - s.hmp[(fi - 1 + HIST) % HIST, w, pal]) * float(FPS)

    # ---- 自己 ----
    me = to_ego(m[k], rot)
    vme = to_ego(mine, rot)
    if delay == 0:
        vme = to_ego(mv[k], rot)
    cm = to_ego(s.cmd[w, k], rot)
    out[w, k, 0] = me[0]
    out[w, k, 1] = me[1]
    out[w, k, 2] = vme[0]
    out[w, k, 3] = vme[1]
    out[w, k, 4] = cm[0] / VMAX
    out[w, k, 5] = cm[1] / VMAX
    out[w, k, 6] = float(s.dly[w, k]) / 24.0
    out[w, k, 7] = s.nk[w, k] * 4.0
    out[w, k, 8] = s.vm[w, k] / VMAX
    out[w, k, 9 + mode] = 1.0
    full = float(WIN_GOALS)
    if mode == 2:
        full = float(LIVES)
    out[w, k, 12] = float(lost[rot]) / full
    if mode != 2:
        out[w, k, 13] = float(lost[2 - rot]) / full
    else:
        out[w, k, 13] = float(on[0] + on[1] + on[2] + on[3]) / 4.0
    out[w, k, 14] = float(s.t[w]) / (TIME_LIMIT_S * float(FPS))
    out[w, k, 15] = wp.clamp((TIME_LIMIT_S - float(s.t[w]) / float(FPS)) / 30.0, 0.0, 1.0)     # 最後 30 秒剩多少
    out[w, k, 16] = float(alive[0] + alive[1] + alive[2]) / 3.0
    out[w, k, 17] = goal_half(mode)
    if privileged == 1:
        out[w, k, 18] = s.mn[w, k][0]
        out[w, k, 19] = s.mn[w, k][1]

    # ---- 其他人 ----
    for i in range(3):
        j = (k + 1 + i) % 4
        if mode == 1:
            j = k ^ (i + 1)
        if seat_used(mode, j):
            o = SELF + i * ENT
            rj = (seat_rot(mode, j) - rot + 4) % 4
            if rj > 0:
                out[w, k, o + 8 + rj] = 1.0
            else:
                out[w, k, o + 1] = 1.0
            out[w, k, o + 8] = float(lost[seat_rot(mode, j)]) / full
            if on[j] == 1:
                pj = to_ego(m[j], rot)
                vj = to_ego(mv[j], rot)
                q = to_ego(s.hmp[f0, w, j], rot)
                o2 = BASE + i * ENT2
                out[w, k, o2] = q[0]
                out[w, k, o2 + 1] = q[1]
                for h2 in range(3):                      # 每 4 格移動多少（換算成速度）
                    q2 = to_ego(s.hmp[(f0 - PAST * (h2 + 1) + 2 * HIST) % HIST, w, j], rot)
                    d2 = (q - q2) * (float(FPS) / float(PAST))
                    out[w, k, o2 + 2 + 2 * h2] = d2[0]
                    out[w, k, o2 + 3 + 2 * h2] = d2[1]
                    q = q2
                out[w, k, o] = 1.0
                out[w, k, o + 2] = pj[0] - me[0]
                out[w, k, o + 3] = pj[1] - me[1]
                out[w, k, o + 4] = pj[0]
                out[w, k, o + 5] = pj[1]
                out[w, k, o + 6] = vj[0]
                out[w, k, o + 7] = vj[1]
                if talk and j == pal:                # 隊友正要往哪動
                    cj = to_ego(s.cmd[w, j], rot)
                    out[w, k, o + 12] = cj[0] / VMAX
                    out[w, k, o + 13] = cj[1] / VMAX
                if privileged == 1:
                    nj = to_ego(s.mn[w, j], rot)
                    out[w, k, o + 12] = float(s.dly[w, j]) / 24.0
                    out[w, k, o + 13] = s.nk[w, j] * 4.0
                    out[w, k, o + 14] = s.vm[w, j] / VMAX
                    out[w, k, o + 15] = nj[0]
                    out[w, k, o + 16] = nj[1]

    # ---- 球，和沒人碰的話接下來 1 秒 ----
    h = 1.0 / float(FPS * FUT_SUB)
    for b in range(NB):
        if alive[b] == 1:
            o = SELF + 3 * ENT + b * BALL
            p = bp[b]
            v = bv[b]
            g = gone[b]
            e = to_ego(p, rot)
            u = to_ego(v, rot)
            out[w, k, o] = 1.0
            o2 = BASE + 3 * ENT2 + b * BALL2
            e2 = to_ego(s.hbp[f0, w, b], rot)
            out[w, k, o2] = e2[0]
            out[w, k, o2 + 1] = e2[1]
            for h2 in range(3):                          # 看到的球速，和 4、8 格以前的球速（中間有沒有被碰過）
                u2 = to_ego(s.hbv[(f0 - PAST * h2 + 2 * HIST) % HIST, w, b], rot)
                out[w, k, o2 + 2 + 2 * h2] = u2[0]
                out[w, k, o2 + 3 + 2 * h2] = u2[1]
            out[w, k, o + 1] = e[0]
            out[w, k, o + 2] = e[1]
            out[w, k, o + 3] = u[0]
            out[w, k, o + 4] = u[1]
            out[w, k, o + 5] = e[0] - me[0]
            out[w, k, o + 6] = e[1] - me[1]
            # 7 秒限制用掉多少：換邊了就從 0 算（最多差一個反應時間）
            if zone_of(p, mode) == zone_of(s.hbp[f0, w, b], mode):
                out[w, k, o + 24] = float(s.hhold[f0, w, b] + delay - skip) / (HOLD_S * float(FPS))
            when = int(0)
            nx = int(0)
            for f in range(60):
                if g < 0:
                    for sub in range(FUT_SUB):
                        if g < 0:
                            v = v * (1.0 - FRICTION * h)
                            p, v, g = hit_walls(p + v * h, v, mode, mask, goal_half(mode))
                            when = f
                if nx < NPATH and f + 1 == PATH_FRAMES[nx]:
                    e = to_ego(p, rot)
                    out[w, k, o + 7 + 2 * nx] = e[0]
                    out[w, k, o + 8 + 2 * nx] = e[1]
                    nx = nx + 1
            if g >= 0:
                out[w, k, o + 19 + (g - rot + 4) % 4] = 1.0
                out[w, k, o + 23] = 1.0 - float(when) / 60.0


def hide_mate(x):
    """把畫面裡的隊友蓋掉（標準 3 的對照組：看不到隊友、其他都一樣）。會改到傳進來的 x"""
    e = x[:, SELF:SELF + 3 * ENT].view(len(x), 3, ENT)
    keep = 1.0 - (e[..., :1] * e[..., 1:2] > 0.5).float()
    e *= keep
    x[:, BASE:BASE + 3 * ENT2].view(len(x), 3, ENT2).mul_(keep)
    return x


def look(g: Game, out: torch.Tensor, privileged=False):
    """把每個座位看到的畫面寫進 out [桌, 4, DIM]"""
    wp.launch(k_view, dim=(g.W, NP), inputs=[g.s, g.fi, int(privileged), wp.from_torch(out, dtype=wp.float32)],
              device=g.device)
    return out
