"""桌上曲棍球的規則和物理。三種玩法共用這一份，訓練跑顯示卡、真人玩跑處理器。

座位和方向：每個座位都有「自己的視角」，自己的球門永遠在下方。
rot = 0/1/2/3 代表球門在桌子的 下/右/上/左。
"""
import math
import os

import torch

from src.base import wp

wp.set_module_options({"enable_backward": False, "max_unroll": 1})

# ---- 玩法 ----
M11, M22, MFFA = 0, 1, 2
MODE_NAMES = ["1對1", "2對2", "4人混戰"]
NP, NB = 4, 3                 # 最多 4 人、3 顆球

# ---- 時間 ----
FPS = 60
SUB = 3                       # 每格畫面算幾小步
FPD = 4                       # AI 每幾格做一次決定（每秒 15 次）
HIST = 52                     # 記住最近幾格（要比最大延遲＋往回看的 12 格長）
MAX_DELAY = 36                # 0.6 秒

# ---- 尺寸和手感：照真實桌上曲棍球，每個數字的來源在 docs/規則和參數依據.md ----
RB, RM = 0.041, 0.05          # 球、擊球器半徑（公尺）
GOAL, GOAL4 = 0.175, 0.205    # 球門半寬，固定不變：1 對 1 我選 35 公分；混戰照四人機台零件表的 41 公分
GOAL22 = 0.25                 # 2 對 2 固定 50 公分：41 公分時兩個人站在門口不動就擋滿了（src/still_guard.py）
VMAX, AMAX = 4.0, 40.0        # 擊球器最快速度、加速度
E_MALLET, E_WALL = 0.8, 0.95  # 彈性
FRICTION = 0.5                # 每秒慢多少（比例）：真實球桌的實測值
VCAP, VSOFT = 6.0, 5.0        # 球速平滑上限；低於 VSOFT 不受影響
NOISE_TAU = 0.15              # 手的誤差會持續多久（秒）
NK = 0.28                     # 手的誤差大小：瞄準測驗平均每秒 3.3 位元、最好約 3.8（python -m src.aim_test）
WIN_GOALS, LIVES = 7, 3
HOLD_S = 7.0                  # 球停在同一邊滿 7 秒，球給對手（正式規則）
HOLD_COST = 1                 # 滿 7 秒「算被進一球、由他開球」的玩法從哪個開始：1 = 2 對 2 和混戰，2 = 只有混戰，0 = 全部，3 = 都沒有
DEAD_HOLD_S = 2.0             # 混戰：球停在已經出局的人那一區，沒人打得到，只等這麼久就重新開球（我們自己定的；7 = 不特別處理）
CREASE = 0.0                  # 球門前禁區的半徑：擊球器不能進去堵球門（我們自己加的，正式規則沒有）；0 = 沒有禁區
FFA_BALLS = 2                 # 混戰同時幾顆球（四人機台可以設 2、3、4 顆，整場固定）；其他玩法照正式規則一顆
TIME_LIMIT_S = 420.0          # 計時器：真實機台的出廠值是 7 分鐘
LIMIT_LOSE = 0                # 時間到：0 = 進球多的贏、一樣多平手；1 = 還在場上的都算輸

# 只給試規則用：環境變數 HOCKEY="VMAX=1.6,E_WALL=0.95" 可以暫時換掉上面的數字
for _kv in filter(None, os.environ.get("HOCKEY", "").split(",")):
    _k, _v = _kv.split("=")
    assert _k in globals(), _k
    globals()[_k] = type(globals()[_k])(float(_v))
    print("暫時換掉規則數字", _k, globals()[_k])
DEC_PER_SEC = FPS / FPD       # 要放在換數字之後，不然 FPD 換了它還是舊的

mat32 = wp.types.matrix(shape=(NB, 2), dtype=float)
mat42 = wp.types.matrix(shape=(NP, 2), dtype=float)

H = 1.0 / (FPS * SUB)
RHO = math.exp(-1.0 / FPS / NOISE_TAU)
RHO_N = math.sqrt(1.0 - RHO * RHO)
FAR = 99.0


# ==== 幾何 ====
@wp.func
def goal_half(mode: int) -> float:
    """球門半寬：固定，不會變"""
    return wp.where(mode == M11, GOAL, wp.where(mode == M22, GOAL22, GOAL4))


@wp.func
def balls_due(mode: int) -> int:
    """場上有幾顆球：1 對 1、2 對 2 一顆，混戰兩顆，整場不變"""
    return wp.where(mode == 2, FFA_BALLS, 1)


@wp.func
def half_x(mode: int) -> float:
    return wp.where(mode == 2, 1.0, 0.5)


@wp.func
def corner_r(mode: int) -> float:
    if mode == 2:
        return 0.3
    return 0.15


@wp.func
def seat_rot(mode: int, s: int) -> int:
    if mode == 0:
        return 2 * s
    if mode == 1:
        return 2 * (s // 2)
    return s


@wp.func
def seat_goal(mode: int, s: int) -> int:
    """這個座位守的是哪個方向的球門（用 rot 編號）"""
    return seat_rot(mode, s)


@wp.func
def seat_used(mode: int, s: int) -> bool:
    return mode != 0 or s < 2


@wp.func
def to_ego(v: wp.vec2, r: int) -> wp.vec2:
    if r == 1:
        return wp.vec2(v[1], -v[0])
    if r == 2:
        return wp.vec2(-v[0], -v[1])
    if r == 3:
        return wp.vec2(-v[1], v[0])
    return v


@wp.func
def to_world(v: wp.vec2, r: int) -> wp.vec2:
    if r == 1:
        return wp.vec2(-v[1], v[0])
    if r == 2:
        return wp.vec2(-v[0], -v[1])
    if r == 3:
        return wp.vec2(v[1], -v[0])
    return v


@wp.func
def clamp_zone(p: wp.vec2, mode: int) -> wp.vec2:
    """擊球器只能在自己的區域（自己視角）"""
    hx = half_x(mode)
    x = p[0]
    y = p[1]
    if mode == 2:
        over = (y + wp.abs(x)) * 0.70710678 + RM
        if over > 0.0:
            x = x - wp.sign(x) * over * 0.70710678
            y = y - over * 0.70710678
    else:
        y = wp.min(y, -RM)
    x = wp.clamp(x, -hx + RM, hx - RM)
    y = wp.max(y, -1.0 + RM)
    if mode == 2:
        y = wp.min(y, -wp.abs(x) - 1.41421356 * RM)
        y = wp.max(y, -1.0 + RM)
    rc = corner_r(mode)
    cx = hx - rc
    cy = -1.0 + rc
    if wp.abs(x) > cx and y < cy:
        d = wp.vec2(wp.abs(x) - cx, y - cy)
        L = wp.length(d)
        if L > rc - RM:
            d = d * ((rc - RM) / L)
            x = wp.sign(x) * (cx + d[0])
            y = cy + d[1]
    if CREASE > 0.0:                                 # 以球門中心為圓心，擊球器邊緣不能進圓內
        d = wp.vec2(x, y + 1.0)
        L = wp.length(d)
        if L < CREASE + RM:
            d = d * ((CREASE + RM) / L)
            x = d[0]
            y = -1.0 + d[1]
    return wp.vec2(x, y)


# ==== 物理 ====
@wp.func
def soft_cap(v: wp.vec2) -> wp.vec2:
    s = wp.length(v)
    if s <= VSOFT:
        return v
    return v * ((VSOFT + (VCAP - VSOFT) * wp.tanh((s - VSOFT) / (VCAP - VSOFT))) / s)


@wp.func
def hit_mallet(p: wp.vec2, v: wp.vec2, m: wp.vec2, mv: wp.vec2):
    d = p - m
    L = wp.length(d)
    if L < RB + RM:
        n = wp.vec2(0.0, 1.0)
        if L > 1.0e-6:
            n = d / L
        vn = wp.dot(v - mv, n)
        if vn < 0.0:
            v = soft_cap(v - (1.0 + E_MALLET) * vn * n)
        p = m + n * (RB + RM)
    return p, v


@wp.func
def hit_balls(pa: wp.vec2, va: wp.vec2, pb: wp.vec2, vb: wp.vec2):
    d = pa - pb
    L = wp.length(d)
    if L < 2.0 * RB:
        n = wp.vec2(1.0, 0.0)
        if L > 1.0e-6:
            n = d / L
        vn = wp.dot(va - vb, n)
        if vn < 0.0:
            va = soft_cap(va - n * (0.95 * vn))
            vb = soft_cap(vb + n * (0.95 * vn))
        pa = pa + n * (RB - 0.5 * L)
        pb = pb - n * (RB - 0.5 * L)
    return pa, va, pb, vb


@wp.func
def hit_walls(p: wp.vec2, v: wp.vec2, mode: int, open_mask: int, gh: float):
    """牆、圓角、門柱、球門。回傳 (位置, 速度, 進了哪個球門；-1 = 沒進)"""
    goal = int(-1)
    for r in range(4):
        hd = 1.0
        if mode != 2 and (r == 1 or r == 3):
            hd = 0.5
        e = to_ego(p, r)
        u = to_ego(v, r)
        if e[1] < -hd + RB:
            is_open = ((open_mask >> r) & 1) == 1
            if is_open and wp.abs(e[0]) < gh:
                if e[1] < -hd:
                    goal = r
                else:
                    post = wp.vec2(wp.sign(e[0]) * gh, -hd)
                    d = e - post
                    L = wp.length(d)
                    if L < RB and L > 1.0e-6:
                        n = d / L
                        vn = wp.dot(u, n)
                        if vn < 0.0:
                            u = u - (1.0 + E_WALL) * vn * n
                        e = post + n * RB
                        p = to_world(e, r)
                        v = to_world(u, r)
            else:
                e = wp.vec2(e[0], -hd + RB)
                if u[1] < 0.0:
                    u = wp.vec2(u[0], -E_WALL * u[1])
                p = to_world(e, r)
                v = to_world(u, r)
    # 圓角
    hx = half_x(mode)
    rc = corner_r(mode)
    cx = hx - rc
    cy = 1.0 - rc
    if goal < 0 and wp.abs(p[0]) > cx and wp.abs(p[1]) > cy:
        c = wp.vec2(wp.sign(p[0]) * cx, wp.sign(p[1]) * cy)
        d = p - c
        L = wp.length(d)
        if L > rc - RB:
            n = d / L
            p = c + n * (rc - RB)
            vn = wp.dot(v, n)
            if vn > 0.0:
                v = v - (1.0 + E_WALL) * vn * n
    return p, v, goal


@wp.func
def drive(v: wp.vec2, cmd: wp.vec2, h: float) -> wp.vec2:
    """擊球器速度往命令靠近，加速度有上限"""
    dv = cmd - v
    L = wp.length(dv)
    m = AMAX * h
    if L > m:
        dv = dv * (m / L)
    return v + dv


@wp.func
def zone_of(p: wp.vec2, mode: int) -> int:
    """球在誰那邊（用球門方向編號）；-1 = 剛好在中線上（開局搶球）"""
    if mode != 2:
        if wp.abs(p[1]) < 1.0e-4:
            return -1
        return wp.where(p[1] < 0.0, 0, 2)
    best = int(0)
    low = float(99.0)
    for r in range(4):
        y = to_ego(p, r)[1]
        if y < low:
            low = y
            best = r
    return best


@wp.func
def open_goals(mode: int, on: wp.vec4i) -> int:
    if mode != 2:
        return 5          # 下和上
    return on[0] + 2 * on[1] + 4 * on[2] + 8 * on[3]


@wp.struct
class State:
    mode: wp.array(dtype=int)
    bp: wp.array2d(dtype=wp.vec2)      # 球
    bv: wp.array2d(dtype=wp.vec2)
    bon: wp.array2d(dtype=int)
    mp: wp.array2d(dtype=wp.vec2)      # 擊球器
    mv: wp.array2d(dtype=wp.vec2)      # 想要的速度（不含誤差）
    mn: wp.array2d(dtype=wp.vec2)      # 手的誤差
    cmd: wp.array2d(dtype=wp.vec2)     # 命令（世界方向）
    on: wp.array(dtype=wp.vec4i)       # 還在場上
    lost: wp.array(dtype=wp.vec4i)     # 每個方向的球門被進幾球
    t: wp.array(dtype=int)             # 這場打了幾格
    age: wp.array(dtype=int)           # 重新開局後過了幾格（推算「現在」時，不能推到開局以前）
    done: wp.array(dtype=int)
    rew: wp.array2d(dtype=float)       # 這場的輸贏分數（每個座位）
    end: wp.array2d(dtype=int)         # 這個座位這次決定結束了
    goals: wp.array2d(dtype=int)       # 累計（考試用，不會歸零）
    touch: wp.array2d(dtype=int)       # 每顆球最後被碰到的時間（格）
    side: wp.array2d(dtype=int)        # 每顆球在誰那邊（zone_of）
    hold: wp.array2d(dtype=int)        # 在同一邊待了幾格
    drop: wp.array(dtype=int)          # 2 對 2 少哪個座位（2 打 1 用）；-1 = 不指定
    fouls: wp.array(dtype=int)         # 累計：超過 7 秒幾次（混戰也含停在出局的人那區 2 秒）
    late: wp.array(dtype=wp.vec2i)     # 累計（球碰到後不到 0.267 秒就進的、全部進球）
    # 身體條件
    dly: wp.array2d(dtype=int)         # 反應延遲（格）
    nk: wp.array2d(dtype=float)        # 手的誤差大小
    vm: wp.array2d(dtype=float)        # 最快速度
    vw: wp.array2d(dtype=int)          # 看畫面的選項（src/view.py）：0 = 原本的；1 = 推算到現在時也算隊友互推；2 = 隊友真正的位置和命令不用猜（即時溝通）；3 = 兩個都要
    # 最近幾格的紀錄
    hbp: wp.array3d(dtype=wp.vec2)
    hbv: wp.array3d(dtype=wp.vec2)
    hbon: wp.array3d(dtype=int)
    hmp: wp.array3d(dtype=wp.vec2)
    hmv: wp.array3d(dtype=wp.vec2)
    hcmd: wp.array3d(dtype=wp.vec2)
    hon: wp.array2d(dtype=wp.vec4i)
    hlost: wp.array2d(dtype=wp.vec4i)
    hhold: wp.array3d(dtype=int)


@wp.func
def push_history(s: State, w: int, f: int):
    for b in range(NB):
        s.hbp[f, w, b] = s.bp[w, b]
        s.hbv[f, w, b] = s.bv[w, b]
        s.hbon[f, w, b] = s.bon[w, b]
        s.hhold[f, w, b] = s.hold[w, b]
    for k in range(NP):
        s.hmp[f, w, k] = s.mp[w, k]
        s.hmv[f, w, k] = s.mv[w, k]
        s.hcmd[f, w, k] = s.cmd[w, k]
    s.hon[f, w] = s.on[w]
    s.hlost[f, w] = s.lost[w]


@wp.func
def place(s: State, w: int, b: int, p: wp.vec2):
    """把球靜止放在 p"""
    s.bp[w, b] = p
    s.bv[w, b] = wp.vec2(0.0, 0.0)
    s.bon[w, b] = 1
    s.touch[w, b] = -100000
    s.side[w, b] = zone_of(p, s.mode[w])
    s.hold[w, b] = 0


@wp.func
def serve(s: State, w: int, b: int, toward: int, rng: wp.uint32) -> wp.uint32:
    """把球放在 toward 那個方向的人面前，由他開球（失分的人、或對手抱球超過 7 秒時）"""
    place(s, w, b, to_world(wp.vec2(wp.randf(rng, -0.2, 0.2), wp.randf(rng, -0.6, -0.5)), toward))
    return rng


@wp.func
def someone(s: State, w: int, skip: int, k: int) -> int:
    """挑一個還在場上的方向（skip 除外）；k = 呼叫的人先抽好的 0～3"""
    if s.mode[w] != 2:
        if skip >= 0:
            return 2 - skip
        return 2 * (k % 2)
    for i in range(4):
        r = (k + i) % 4
        if s.on[w][r] == 1 and r != skip:
            return r
    return k


@wp.func
def finish(s: State, w: int):
    """一場結束：算輸贏分數。總和是零。"""
    mode = s.mode[w]
    lost = s.lost[w]
    s.done[w] = 1
    if LIMIT_LOSE == 1 and s.t[w] >= int(TIME_LIMIT_S * float(FPS)):
        for k in range(NP):
            if seat_used(mode, k) and s.on[w][k] == 1:
                s.end[w, k] = 1
                s.rew[w, k] = -1.0
        return
    if mode != 2:
        d = lost[2] - lost[0]
        r = 0.0
        if d > 0:
            r = 1.0
        if d < 0:
            r = -1.0
        for k in range(NP):
            if seat_used(mode, k):
                s.end[w, k] = 1
                if seat_rot(mode, k) == 0:
                    s.rew[w, k] = r
                else:
                    s.rew[w, k] = -r
        return
    on = s.on[w]
    best = int(1000)
    for k in range(NP):
        if on[k] == 1:
            best = wp.min(best, lost[k])
    m = int(0)
    for k in range(NP):
        if on[k] == 1 and lost[k] == best:
            m += 1
    for k in range(NP):
        if on[k] == 1:
            s.end[w, k] = 1
            if lost[k] == best:
                s.rew[w, k] = (1.0 - float(m - 1) / 3.0) / float(m)
            else:
                s.rew[w, k] = -1.0 / 3.0


@wp.func
def score_goal(s: State, w: int, b: int, g: int, scored: bool):
    """球 b 進了 g 方向的球門；scored = False 是滿 7 秒算被進一球"""
    mode = s.mode[w]
    s.bon[w, b] = 0
    s.bp[w, b] = wp.vec2(0.0, 0.0)
    s.bv[w, b] = wp.vec2(0.0, 0.0)
    lost = s.lost[w]
    lost[g] = lost[g] + 1
    s.lost[w] = lost
    if scored:                               # 滿 7 秒算被進一球時，不算進球統計
        s.goals[w, g] = s.goals[w, g] + 1
        q = s.late[w]
        if s.t[w] - s.touch[w, b] < 16:
            q[0] = q[0] + 1
        q[1] = q[1] + 1
        s.late[w] = q
    if mode != 2:
        if lost[g] >= WIN_GOALS:
            finish(s, w)
        return
    if lost[g] >= LIVES:
        on = s.on[w]
        on[g] = 0
        s.on[w] = on
        s.end[w, g] = 1
        s.rew[w, g] = -1.0 / 3.0
        s.mp[w, g] = wp.vec2(FAR, FAR)
        s.mv[w, g] = wp.vec2(0.0, 0.0)
        s.cmd[w, g] = wp.vec2(0.0, 0.0)
        if on[0] + on[1] + on[2] + on[3] <= 1:
            finish(s, w)


@wp.func
def loser_serves(s: State, w: int, b: int, g: int, rng: wp.uint32) -> wp.uint32:
    """失分的人開球；他出局了就隨機給一個還在場上的人"""
    mode = s.mode[w]
    if s.done[w] == 0 and s.bon[w, 0] + s.bon[w, 1] + s.bon[w, 2] < balls_due(mode):
        toward = g
        if mode == 2 and s.on[w][g] == 0:
            toward = someone(s, w, g, wp.randi(rng, 0, 4))
        rng = serve(s, w, b, toward, rng)
    return rng


@wp.func
def one_frame(s: State, w: int, rng: wp.uint32) -> wp.uint32:
    mode = s.mode[w]
    for k in range(NP):
        z = wp.vec2(wp.randn(rng), wp.randn(rng))
        s.mn[w, k] = s.mn[w, k] * RHO + z * RHO_N
    for sub in range(SUB):
        on = s.on[w]
        mask = open_goals(mode, on)
        old = mat42()
        for k in range(NP):
            old[k] = s.mp[w, k]
            if on[k] == 1:
                r = seat_rot(mode, k)
                c = s.cmd[w, k]
                L = wp.length(c)
                if L > s.vm[w, k]:
                    c = c * (s.vm[w, k] / L)
                v = drive(s.mv[w, k], c, H)
                s.mv[w, k] = v
                real = v + s.mn[w, k] * (wp.length(v) * s.nk[w, k])
                s.mp[w, k] = to_world(clamp_zone(to_ego(s.mp[w, k] + real * H, r), mode), r)
        if mode == 1:
            for a in range(2):
                i = 2 * a
                d = s.mp[w, i] - s.mp[w, i + 1]
                L = wp.length(d)
                if L < 2.0 * RM:
                    n = wp.vec2(1.0, 0.0)
                    if L > 1.0e-6:
                        n = d / L
                    push = n * (RM - 0.5 * L)
                    s.mp[w, i] = to_world(clamp_zone(to_ego(s.mp[w, i] + push, i), mode), i)
                    s.mp[w, i + 1] = to_world(clamp_zone(to_ego(s.mp[w, i + 1] - push, i), mode), i)
        # 球和球
        for a in range(NB):
            for b in range(a):
                if s.bon[w, a] == 1 and s.bon[w, b] == 1:
                    pa, va, pb, vb = hit_balls(s.bp[w, a], s.bv[w, a], s.bp[w, b], s.bv[w, b])
                    s.bp[w, a] = pa
                    s.bv[w, a] = va
                    s.bp[w, b] = pb
                    s.bv[w, b] = vb
        for b in range(NB):
            if s.bon[w, b] == 1 and s.done[w] == 0:
                v = s.bv[w, b] * (1.0 - FRICTION * H)
                p = s.bp[w, b] + v * H
                for k in range(NP):
                    if on[k] == 1:
                        q = s.mp[w, k]
                        if wp.length(p - q) < RB + RM:
                            p, v = hit_mallet(p, v, q, (q - old[k]) / H)
                            s.touch[w, b] = s.t[w]
                p, v, g = hit_walls(p, v, mode, mask, goal_half(mode))
                s.bp[w, b] = p
                s.bv[w, b] = v
                if g >= 0:
                    score_goal(s, w, b, g, True)
                    rng = loser_serves(s, w, b, g, rng)
    s.t[w] = s.t[w] + 1
    s.age[w] = s.age[w] + 1
    # 7 秒限制：球在同一邊待太久，就給對手
    for b in range(NB):
        if s.bon[w, b] == 1 and s.done[w] == 0:
            where = zone_of(s.bp[w, b], mode)
            if where != s.side[w, b]:
                s.side[w, b] = where
                s.hold[w, b] = 0
            else:
                s.hold[w, b] = s.hold[w, b] + 1
                if mode == 2 and s.on[w][where] == 0:        # 出局的人那一區：計時直接跳到剩 2 秒
                    s.hold[w, b] = wp.max(s.hold[w, b], int((HOLD_S - DEAD_HOLD_S) * float(FPS)) + 1)
                if s.hold[w, b] >= int(HOLD_S * float(FPS)):
                    s.fouls[w] = s.fouls[w] + 1
                    if where >= 0 and mode >= HOLD_COST and (mode != 2 or s.on[w][where] == 1):
                        score_goal(s, w, b, where, False)
                        rng = loser_serves(s, w, b, where, rng)
                    else:
                        rng = serve(s, w, b, someone(s, w, where, wp.randi(rng, 0, 4)), rng)
    # 球數不夠就補
    cnt = s.bon[w, 0] + s.bon[w, 1] + s.bon[w, 2]
    if s.done[w] == 0 and cnt < balls_due(mode):
        for b in range(NB):
            if s.bon[w, b] == 0 and cnt >= 0:
                rng = serve(s, w, b, someone(s, w, -1, wp.randi(rng, 0, 4)), rng)
                cnt = -1
    if s.done[w] == 0 and s.t[w] >= int(TIME_LIMIT_S * float(FPS)):
        finish(s, w)
    return rng


@wp.kernel
def k_advance(s: State, frames: int, fi: int, seed: int):
    w = wp.tid()
    rng = wp.rand_init(seed, w)
    for f in range(frames):
        if s.done[w] == 0:
            rng = one_frame(s, w, rng)
        push_history(s, w, (fi + 1 + f) % HIST)


@wp.kernel
def k_reset(s: State, force: wp.array(dtype=int), p_mid: float, p_drop: float, seed: int, pair: int):
    """重新開一場。p_mid = 從比賽中途開始的比例（比分、球、位置都隨機）；
    pair = 連續幾桌用同樣的開局（考試換邊時用）"""
    w = wp.tid()
    if force[w] == 0:
        return
    rng = wp.rand_init(seed, w // pair)
    mode = s.mode[w]
    mid = wp.randf(rng) < p_mid
    on = wp.vec4i(1, 1, 1, 1)
    if mode == 0:
        on = wp.vec4i(1, 1, 0, 0)
    lost = wp.vec4i(0, 0, 0, 0)
    if mid:
        if mode != 2:
            lost[0] = wp.randi(rng, 0, WIN_GOALS)
            lost[2] = wp.randi(rng, 0, WIN_GOALS)
        else:
            alive = int(4)
            for k in range(NP):
                lost[k] = wp.randi(rng, 0, LIVES)
                if alive > 2 and wp.randf(rng) < 0.2:
                    on[k] = 0
                    lost[k] = LIVES
                    alive -= 1
    if mode == 1:
        gone = s.drop[w]
        if gone < 0 and wp.randf(rng) < p_drop:
            gone = wp.randi(rng, 0, 4)
        if gone >= 0:
            on[gone] = 0
    s.on[w] = on
    s.lost[w] = lost
    s.done[w] = 0
    s.t[w] = 0
    s.age[w] = 0
    if mid:
        s.t[w] = wp.randi(rng, 0, int(TIME_LIMIT_S * float(FPS)) - 10 * FPS)
    for k in range(NP):
        s.mv[w, k] = wp.vec2(0.0, 0.0)
        s.mn[w, k] = wp.vec2(0.0, 0.0)
        s.cmd[w, k] = wp.vec2(0.0, 0.0)
        s.rew[w, k] = 0.0
        s.end[w, k] = 0
        x = 0.0
        y = -0.8
        if mode == 1:
            x = 0.2
            if k == 1 or k == 3:
                x = -0.2
        if mid:
            hx = half_x(mode)
            x = wp.randf(rng, -hx, hx)
            y = wp.randf(rng, -1.0, 0.0)
        r = seat_rot(mode, k)
        if on[k] == 1:
            s.mp[w, k] = to_world(clamp_zone(wp.vec2(x, y), mode), r)
        else:
            s.mp[w, k] = wp.vec2(FAR, FAR)
    nb = balls_due(mode)
    for b in range(NB):
        s.bon[w, b] = 0
        s.bp[w, b] = wp.vec2(0.0, 0.0)
        s.bv[w, b] = wp.vec2(0.0, 0.0)
        s.touch[w, b] = -100000
        s.side[w, b] = -1
        s.hold[w, b] = 0
        if b < nb:
            if mode == 2:
                rng = serve(s, w, b, someone(s, w, -1, wp.randi(rng, 0, 4)), rng)
            else:
                place(s, w, b, wp.vec2(wp.randf(rng, -0.25, 0.25), 0.0))      # 開局：放中線，兩邊搶
            if mid:
                hx = half_x(mode)
                s.bp[w, b] = wp.vec2(wp.randf(rng, -hx + 0.1, hx - 0.1), wp.randf(rng, -0.85, 0.85))
                a = wp.randf(rng, 0.0, 6.2831853)
                s.bv[w, b] = wp.vec2(wp.cos(a), wp.sin(a)) * wp.randf(rng) * wp.randf(rng, 0.0, VSOFT)
                s.side[w, b] = zone_of(s.bp[w, b], mode)
                s.hold[w, b] = int(wp.randf(rng) * wp.randf(rng) * 0.9 * HOLD_S * float(FPS))
    for f in range(HIST):
        push_history(s, w, f)


class Game:
    """一批同時進行的比賽。所有陣列都可以直接當 torch 張量用（共用記憶體）。"""

    def __init__(self, modes, device="cuda", seed=0):
        modes = torch.as_tensor(modes, dtype=torch.int32)
        self.device, self.W, self.seed = device, len(modes), seed * 1_000_003 + 17
        W = self.W
        self.x = {}
        s = State()

        def arr(name, shape, dtype, tail=(), init=0.0, kind=torch.float32):
            t = torch.full(tuple(shape) + tuple(tail), init, dtype=kind, device=device)
            self.x[name] = t
            setattr(s, name, wp.from_torch(t, dtype={int: wp.int32, float: wp.float32}.get(dtype, dtype)))
        i32 = torch.int32
        arr("mode", (W,), int, kind=i32, init=0)
        for n, k in (("bp", NB), ("bv", NB), ("mp", NP), ("mv", NP), ("mn", NP), ("cmd", NP)):
            arr(n, (W, k), wp.vec2, (2,))
            if n != "mn":
                arr("h" + n, (HIST, W, k), wp.vec2, (2,))
        for n in ("on", "lost"):
            arr(n, (W,), wp.vec4i, (4,), 0, i32)
            arr("h" + n, (HIST, W), wp.vec4i, (4,), 0, i32)
        arr("bon", (W, NB), int, kind=i32, init=0)
        arr("hbon", (HIST, W, NB), int, kind=i32, init=0)
        for n in ("t", "done", "age"):
            arr(n, (W,), int, kind=i32, init=0)
        arr("rew", (W, NP), float)
        arr("end", (W, NP), int, kind=i32, init=0)
        arr("goals", (W, NP), int, kind=i32, init=0)
        arr("touch", (W, NB), int, kind=i32, init=0)
        for n in ("side", "hold"):
            arr(n, (W, NB), int, kind=i32, init=0)
        arr("hhold", (HIST, W, NB), int, kind=i32, init=0)
        arr("fouls", (W,), int, kind=i32, init=0)
        arr("drop", (W,), int, kind=i32, init=-1)
        self.p_drop = 0.0                      # 2 對 2 有多少比例變成 2 打 1（訓練用，少誰是隨機的）
        arr("late", (W,), wp.vec2i, (2,), 0, i32)
        arr("dly", (W, NP), int, kind=i32, init=16)
        arr("nk", (W, NP), float)
        arr("vm", (W, NP), float, init=VMAX)
        arr("vw", (W, NP), int, kind=i32, init=0)
        self.x["mode"].copy_(modes)
        self.s, self.fi = s, 0
        self.used = torch.ones(W, NP, dtype=torch.bool, device=device)
        self.used[self.x["mode"] == M11, 2:] = False
        self._all = wp.from_torch(torch.ones(W, dtype=i32, device=device), dtype=wp.int32)

    def __getattr__(self, name):
        x = self.__dict__.get("x", {})
        if name in x:
            return x[name]
        raise AttributeError(name)

    def _seed(self):
        self.seed = (self.seed * 1103515245 + 12345) & 0x7FFFFFFF
        return self.seed

    def reset(self, p_mid=0.0, only_done=False, pair=1):
        f = self.s.done if only_done else self._all
        wp.launch(k_reset, dim=self.W, inputs=[self.s, f, p_mid, self.p_drop, self._seed(), pair], device=self.device)

    def advance(self, frames=FPD):
        wp.launch(k_advance, dim=self.W, inputs=[self.s, frames, self.fi, self._seed()], device=self.device)
        self.fi = (self.fi + frames) % HIST


def rotations(modes: torch.Tensor) -> torch.Tensor:
    """每個座位的方向編號 [W, 4]"""
    k = torch.arange(NP, device=modes.device)
    m = modes[:, None]
    return torch.where(m == M11, 2 * k % 4, torch.where(m == M22, 2 * (k // 2), k)).long()
