"""規則和畫面的測試：不穿牆、公平、處理器和顯示卡一致、不能偷看。"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.game import FPD, FPS, HIST, M11, NB, RB, RM, VCAP, VMAX, Game, rotations  # noqa: E402
from src.view import BALL, BASE, DIM, ENT, SELF, look  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def random_play(g, n, seed=0, scale=2.0):
    gen = torch.Generator(g.device).manual_seed(seed)
    for _ in range(n):
        g.cmd.copy_(torch.randn(g.W, 4, 2, device=g.device, generator=gen) * scale)
        g.advance()


def test_ball_stays_on_table_and_speed_capped():
    g = Game([i % 3 for i in range(3000)], DEV, seed=1)
    g.nk.fill_(0.2)
    g.reset(0.5)
    for i in range(20):
        random_play(g, 15, i)
        on = g.bon == 1
        hx = torch.where(g.mode == 2, 1.0, 0.5)[:, None]
        assert not torch.isnan(g.bp).any()
        assert (g.bp[..., 0].abs() <= hx + 1e-3)[on].all() and (g.bp[..., 1].abs() <= 1.001)[on].all()
        assert g.bv.norm(dim=-1).max() <= VCAP + 1e-3
        g.reset(0.5, only_done=True)
    assert g.goals.sum() > 0


def test_full_speed_shot_time():
    """最快的球從中線到球門約 0.17～0.2 秒（真實版，靠站位和猜）"""
    g = Game([M11], "cpu")
    g.reset()
    g.mp[:] = torch.tensor([[0.4, -0.5], [-0.4, 0.5], [99, 99], [99, 99]])
    g.bp[0, 0], g.bv[0, 0] = torch.tensor([0.0, 0.0]), torch.tensor([0.0, -VCAP])
    n = 0
    while g.goals.sum() == 0 and n < 200:
        g.advance(1)
        n += 1
    assert 0.16 * FPS <= n <= 0.22 * FPS


@pytest.mark.parametrize("mode,k", [(0, 2), (1, 2), (2, 1), (2, 2), (2, 3)])
def test_every_seat_is_equal(mode, k):
    """把整個場面轉一個方向，結果也只是轉一個方向（沒有座位佔便宜）"""
    from src.base import wp  # noqa: F401
    a, b = Game([mode] * 500, DEV, seed=3), Game([mode] * 500, DEV, seed=3)
    a.reset(1.0)
    turn = {1: lambda v: torch.stack([-v[..., 1], v[..., 0]], -1), 2: lambda v: -v,
            3: lambda v: torch.stack([v[..., 1], -v[..., 0]], -1)}[k]
    perm = {0: [1, 0, 2, 3], 1: [2, 3, 0, 1], 2: [(i - k) % 4 for i in range(4)]}[mode]
    gperm = [(i - k) % 4 for i in range(4)]
    for n in ("t", "bon", "done", "hold"):
        b.x[n].copy_(a.x[n])
    b.side.copy_(torch.where(a.side < 0, a.side, (a.side + k) % 4))
    b.bp.copy_(turn(a.bp)), b.bv.copy_(turn(a.bv))
    b.mp.copy_(torch.where(a.mp > 50, a.mp, turn(a.mp))[:, perm])
    b.on.copy_(a.on[:, perm])
    b.lost.copy_(a.lost[:, gperm])
    gen = torch.Generator(DEV).manual_seed(0)
    for _ in range(6):
        c = torch.randn(500, 4, 2, device=DEV, generator=gen) * 2
        a.cmd.copy_(c), b.cmd.copy_(turn(c)[:, perm])
        a.advance(), b.advance()
    ok = (a.goals.sum(1) == 0) & (b.goals.sum(1) == 0) & (a.bon.sum(1) == b.bon.sum(1))
    # 加球是隨機的，只比沒有加球的桌子；少數桌子因為小數誤差會慢慢分開
    err = (turn(a.bp) - b.bp).norm(dim=-1).amax(1)[ok]
    assert ok.sum() > 200 and (err < 1e-2).float().mean() > 0.95


@pytest.mark.skipif(DEV == "cpu", reason="沒有顯示卡")
def test_cpu_and_gpu_agree():
    a, b = Game([i % 3 for i in range(300)], "cuda", 5), Game([i % 3 for i in range(300)], "cpu", 5)
    a.reset(1.0)
    for n in a.x:
        b.x[n].copy_(a.x[n])
    b.seed = a.seed
    gen = torch.Generator().manual_seed(0)
    for _ in range(6):
        c = torch.randn(300, 4, 2, generator=gen) * 2
        a.cmd.copy_(c), b.cmd.copy_(c)
        a.advance(), b.advance()
    err = (a.bp.cpu() - b.bp).norm(dim=-1).amax(1)
    assert (err < 1e-2).float().mean() > 0.97
    va, vb = torch.zeros(300, 4, DIM, device="cuda"), torch.zeros(300, 4, DIM)
    look(a, va), look(b, vb)
    assert ((va.cpu() - vb).abs().amax((1, 2)) < 0.05).float().mean() > 0.9


def test_no_peeking():
    """延遲時間內才發生的事不管怎麼改，AI 看到的都完全相同（自己下的命令除外）"""
    g = Game([i % 3 for i in range(900)], DEV, seed=7)
    g.reset(0.5)
    g.dly.fill_(16)
    random_play(g, 12)
    a = look(g, torch.zeros(900, 4, DIM, device=DEV)).clone()
    for back in range(16):                     # 最近 16 格全部改成亂數
        f = (g.fi - back) % HIST
        for n in ("hbp", "hbv", "hmp", "hmv"):
            g.x[n][f] = torch.randn_like(g.x[n][f])
        g.hbon[f], g.hlost[f], g.hon[f] = 0, 1, 0
    for n in ("bp", "bv", "mp", "mv", "mn"):
        g.x[n].normal_()
    g.bon.fill_(1), g.lost.fill_(2), g.on.fill_(0)
    b = look(g, torch.zeros(900, 4, DIM, device=DEV))
    assert a.abs().sum() > 0 and torch.equal(a, b)
    f = (g.fi - 16) % HIST                        # 反過來：第 16 格前的事要看得到
    g.hbp[f] += 0.05
    assert not torch.equal(a, look(g, torch.zeros(900, 4, DIM, device=DEV)))


@pytest.mark.parametrize("dly, vw", [(1, 0), (6, 0), (16, 0), (36, 0), (17, 1), (17, 3), (6, 2)])
def test_no_peeking_any_field_any_seat(dly, vw):
    """每個座位：反應時間以內的歷史、全部的現況、別人的身體和命令都打亂，它看到的畫面要完全一樣。
    隊友即時溝通（vw 有 2）時，只有「2 對 2 的隊友自己在哪、正要往哪動」可以知道，球和對手照樣不行"""
    modes, W = [i % 3 for i in range(150)], 150
    g = Game(modes, "cpu", seed=7 + dly)
    g.nk.fill_(0.28), g.reset(0.5), g.dly.fill_(dly), g.vw.fill_(vw)
    random_play(g, 14)
    a = look(g, torch.zeros(W, 4, DIM)).clone()
    pair = g.mode == 1
    for k in range(4):
        h = Game(modes, "cpu", seed=1)
        for n in g.x:
            h.x[n].copy_(g.x[n])
        h.fi = g.fi
        cmd = h.cmd[:, k].clone()
        for back in range(dly):
            f = (h.fi - back) % HIST
            old, pal = h.hcmd[f][:, k].clone(), h.hmp[f][:, k ^ 1].clone()      # 自己下過的命令自己記得
            for n in ("hbp", "hbv", "hmp", "hmv", "hcmd"):
                h.x[n][f] = torch.randn_like(h.x[n][f])
            h.hcmd[f][:, k] = old
            if vw & 2:
                h.hmp[f][pair, k ^ 1] = pal[pair]
            for n in ("hbon", "hon", "hlost", "hhold"):
                h.x[n][f] = torch.randint(0, 3, h.x[n][f].shape, dtype=torch.int32)
        for n in ("bp", "bv", "mp", "mv", "mn", "cmd", "rew"):
            h.x[n].normal_()
        for n in ("bon", "on", "lost", "hold", "side", "touch", "done", "end", "goals", "fouls", "late"):
            h.x[n].copy_(torch.randint(0, 3, h.x[n].shape, dtype=torch.int32))
        o = [j for j in range(4) if j != k]
        h.cmd[:, k], h.dly[:, o], h.nk[:, o], h.vm[:, o], h.vw[:, o] = cmd, 3, 0.9, 1.0, 0
        if vw & 2:
            h.cmd[pair, k ^ 1] = g.cmd[pair, k ^ 1]
        assert torch.equal(a[:, k], look(h, torch.zeros(W, 4, DIM))[:, k])


def test_right_after_a_new_game_nothing_is_replayed_from_before_it():
    """剛開局（訓練會從球正在飛的局面開始）：推算「現在」不能多走開局以前的時間"""
    g = Game([i % 3 for i in range(300)], "cpu", seed=3)
    g.nk.fill_(0.0), g.dly.fill_(16)
    g.reset(1.0)
    for n in range(3):
        now, true = look(g, torch.zeros(300, 4, DIM)), look(g, torch.zeros(300, 4, DIM), True)
        ball = slice(SELF + 3 * ENT, SELF + 3 * ENT + 5)
        used = g.used
        d = (now[used][:, ball] - true[used][:, ball]).abs()
        assert d.max() < 1e-4 if n == 0 else d.median() < 1e-3
        g.cmd.zero_(), g.advance()


def test_predicted_path_uses_the_same_steps_as_the_rules():
    from src.game import SUB
    from src.view import FUT_SUB
    assert FUT_SUB == SUB


def test_old_pictures_are_what_was_really_there():
    """「沒推算過的舊畫面」就是反應時間之前真正的位置和速度（自己視角），最慢的反應也夠用"""
    from src.view import BALL2, ENT2, PAST
    torch.manual_seed(18)                                                # 這組亂數有一桌剛好比完（球收走了，本來就看不到）
    for dly in (0, 16, 36):
        g = Game([M11] * 50, "cpu", seed=8)
        g.dly.fill_(dly)
        g.reset(0.5)
        log = []
        for _ in range(16):
            g.cmd.copy_(torch.randn(50, 4, 2) * 3)
            for _ in range(4):
                g.advance(1)
                log.append((g.bp[:, 0].clone(), g.bv[:, 0].clone(), g.mp[:, 0].clone()))
        x = look(g, torch.zeros(50, 4, DIM))[:, 1]                       # 坐對面的人：x、y 都反過來；對手是座位 0
        now = len(log) - 1 - dly
        b, e = x[:, BASE + 3 * ENT2:][:, :BALL2], x[:, BASE:BASE + 3 * ENT2].view(50, 3, ENT2)[:, 2]
        want = torch.cat([-log[now][0], *(-log[now - PAST * i][1] for i in range(3))], 1)
        on = g.done == 0
        assert on.sum() >= 45 and (b[~on] == 0).all()
        assert torch.allclose(b[on], want[on], atol=1e-5)
        step = [-(log[now - PAST * i][2] - log[now - PAST * (i + 1)][2]) * 60 / PAST for i in range(3)]
        assert torch.allclose(e[on], torch.cat([-log[now][2], *step], 1)[on], atol=1e-3)


def test_replay_to_now_is_exact_when_nobody_surprises():
    """手沒有誤差、對手不動時，重新走到現在的結果要等於真正的現況"""
    g = Game([M11] * 1000, DEV, seed=9)
    g.dly.fill_(16)
    g.reset(0.0)
    gen = torch.Generator(DEV).manual_seed(0)
    for _ in range(12):
        c = torch.randn(1000, 4, 2, device=DEV, generator=gen) * 2
        c[:, 1] = 0
        g.cmd.copy_(c)
        g.advance()
    see, true = (look(g, torch.zeros(1000, 4, DIM, device=DEV), p)[:, 0] for p in (False, True))
    ok = g.goals.sum(1) == 0
    b = SELF + 3 * ENT
    err = (see[:, [0, 1, b + 1, b + 2]] - true[:, [0, 1, b + 1, b + 2]]).abs().amax(1)[ok]
    assert ok.sum() > 500 and (err < 2e-3).float().mean() > 0.98


def doubles(W=400, vw=0, dly=17):
    """2 對 2、手不歪、對手不動"""
    g = Game([1] * W, "cpu", seed=5)
    g.p_drop = 0.0
    g.nk.fill_(0.0), g.dly.fill_(dly), g.vw.fill_(vw), g.reset(0.0)
    return g


def seen(g, k=0):
    """座位 k 看到的：自己的位置、隊友的位置速度命令；和真正的現況"""
    see, true = (look(g, torch.zeros(g.W, 4, DIM), p)[:, k] for p in (False, True))
    e = SELF + 0 * ENT                                                   # 第一格就是隊友
    assert (see[:, e + 1] == 1).all() and (true[:, e + 1] == 1).all(), "這一格要是隊友"
    return see, true, e


def test_teammates_pushing_each_other_is_replayed():
    """選項 1：反應時間以內才撞上站著不動的隊友，推算到現在的位置要和真的一樣；沒開就會穿過去"""
    out = {}
    for vw in (0, 1):
        g = doubles(vw=vw)
        far = torch.randn(g.W, 2, generator=torch.Generator().manual_seed(1)) * 2
        for n in range(20):
            g.cmd.zero_()
            g.cmd[:, 0] = far if n < 14 else (g.mp[:, 1] - g.mp[:, 0]) * 30          # 先走開，再朝隊友衝
            g.advance(2)
        see, true, e = seen(g)
        near = (g.mp[:, 0] - g.mp[:, 1]).norm(dim=1) < 2 * RM + 1e-4
        ok = near & (g.goals.sum(1) == 0)
        assert ok.sum() > 100
        out[vw] = torch.maximum((see - true)[ok][:, [0, 1]].abs().amax(1), (see - true)[ok][:, [e + 4, e + 5]].abs().amax(1))
    assert (out[1] < 2e-3).float().mean() > 0.9 and out[0].median() > 5e-3 and out[1].median() < 1e-4


def test_teammates_who_talk_know_where_each_other_is_now():
    """選項 3：隊友一直亂動，還是知道它現在真正在哪、多快、正要往哪動；自己被它推到哪也推算得對。沒開的話會差很多"""
    out = {}
    for vw in (1, 3):
        g = doubles(vw=vw)
        gen = torch.Generator().manual_seed(2)
        for _ in range(30):
            g.cmd.copy_(torch.randn(g.W, 4, 2, generator=gen) * 3)
            g.advance(2)
        for k in range(4):
            see, true, e = seen(g, k)
            on = g.done == 0
            d = (see - true)[on].abs()
            out[vw, k] = d[:, [e + 4, e + 5]].amax(1), d[:, [0, 1]].amax(1)
            if vw & 2:
                assert d[:, [e + 6, e + 7]].median() < 0.02 and d[:, [e + 4, e + 5]].max() < 1e-4
                side = 1.0 if k < 2 else -1.0
                assert torch.allclose(see[on][:, [e + 12, e + 13]], side * g.cmd[on][:, k ^ 1] / VMAX, atol=1e-5)
                for j in range(1, 3):                                    # 對手的命令不能知道
                    assert (see[:, [SELF + j * ENT + 12, SELF + j * ENT + 13]] == 0).all()
            else:
                assert (see[:, [e + 12, e + 13]] == 0).all()
    for k in range(4):
        assert out[1, k][0].median() > 0.05 and (out[3, k][1] < 2e-3).float().mean() > 0.9


def test_rotations_match_goals():
    r = rotations(torch.tensor([0, 1, 2]))
    assert r.tolist() == [[0, 2, 0, 2], [0, 0, 2, 2], [0, 1, 2, 3]]
    assert NB * BALL + 3 * ENT + SELF == BASE < DIM and FPD == 4 and RB < RM and 0 < VMAX <= VCAP


def test_hand_limits_are_the_same_for_everyone():
    """不管下多大的命令，每個人的手速和起步都不能超過上限；命令要晚一個反應時間才看得到結果"""
    from src.game import AMAX
    g = Game([i % 3 for i in range(300)], "cpu", seed=2)
    g.reset()
    last = g.mv.clone()
    for i in range(20):
        g.cmd.copy_(torch.randn(300, 4, 2) * 100)
        g.advance(1)
        assert g.mv.norm(dim=-1).max() <= VMAX + 1e-4
        live = (g.done == 0)[:, None] & (g.on == 1)
        assert (g.mv - last).norm(dim=-1)[live].max() <= AMAX / FPS + 1e-4
        last = g.mv.clone()
