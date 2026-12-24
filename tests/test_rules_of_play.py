"""比賽規則：先進 7 球、計時器、7 秒限制、誰開球、混戰淘汰。"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.game import (DEAD_HOLD_S, FPS, HOLD_S, LIVES, M11, M22, MFFA, RB, TIME_LIMIT_S, WIN_GOALS,  # noqa: E402
                      Game)

AIM = {0: (0.0, -0.9), 1: (0.9, 0.0), 2: (0.0, 0.9), 3: (-0.9, 0.0)}      # 每個方向球門前面




def shoot(g, goal):
    """把第一顆在場上的球直接射進某個方向的球門"""
    x, y = AIM[goal]
    on = g.on[0].clone()
    b = int(g.bon[0].argmax())
    g.bp[0, b] = torch.tensor([x, y])
    g.bv[0, b] = torch.tensor([x, y]) * 2
    keep = g.mp.clone()
    g.mp[0][on == 1] = torch.tensor([[0.35, -0.6], [0.6, 0.35], [-0.35, 0.6], [-0.6, -0.35]])[on == 1]
    if g.mode[0] != MFFA:
        g.mp.copy_(keep), g.mp[0, 0].copy_(torch.tensor([0.4, -0.3])), g.mp[0, 1].copy_(
            torch.tensor([0.4, 0.3]) if g.mode[0] == M11 else torch.tensor([-0.4, -0.3]))
        if g.mode[0] == M22:
            g.mp[0, 2], g.mp[0, 3] = torch.tensor([0.4, 0.3]), torch.tensor([-0.4, 0.3])
    before = int(g.goals[0, goal])
    g.advance(8)
    assert int(g.goals[0, goal]) == before + 1


@pytest.mark.parametrize("mode", [M11, M22])
def test_first_to_seven_wins(mode):
    g = Game([mode], "cpu")
    g.reset()
    for i in range(WIN_GOALS):
        assert g.done[0] == 0
        shoot(g, 2)
    assert g.done[0] == 1
    team0 = [0] if mode == M11 else [0, 1]
    for k in range(4):
        if g.used[0, k]:
            assert g.rew[0, k] == (1 if k in team0 else -1) and g.end[0, k] == 1


def test_ffa_elimination_and_last_one_wins():
    g = Game([MFFA], "cpu")
    g.reset()
    for n, out in enumerate((1, 3, 2)):
        for i in range(LIVES):
            assert g.on[0, out] == 1
            shoot(g, out)
        assert g.on[0, out] == 0 and g.end[0, out] == 1 and g.rew[0, out] == pytest.approx(-1 / 3)
        assert g.done[0] == (1 if n == 2 else 0)
    assert g.rew[0, 0] == 1 and g.rew[0].sum() == pytest.approx(0, abs=1e-6)


def test_closed_goal_is_a_wall():
    g = Game([MFFA], "cpu")
    g.reset()
    for i in range(LIVES):
        shoot(g, 1)
    n = int(g.goals[0, 1])
    g.bon[0] = torch.tensor([1, 0, 0])
    g.bp[0, 0], g.bv[0, 0] = torch.tensor([0.9, 0.0]), torch.tensor([1.8, 0.0])
    g.advance(6)
    assert int(g.goals[0, 1]) == n and g.bv[0, 0, 0] < 0


def test_number_of_balls_and_goal_width_never_change():
    """1 對 1、2 對 2 一顆，混戰兩顆，從頭到尾一樣；球門寬度也不會變（我們 12/23 決定）"""
    from src.game import FFA_BALLS, GOAL, GOAL22, GOAL4
    g = Game([M11, M22, MFFA] * 20, "cpu", 4)
    g.reset()
    for t in (0, 60, 300):
        g.t.fill_(int(t * FPS))
        g.advance(2)
        assert g.bon.sum(1).tolist() == [1, 1, FFA_BALLS] * 20
    for mode, half in ((M11, GOAL), (M22, GOAL22), (MFFA, GOAL4)):
        for t in (0, 300):
            for x, goes_in in ((half - RB - 0.01, True), (half + 0.01, False)):
                g = Game([mode], "cpu")
                g.reset()
                g.t.fill_(int(t * FPS))
                g.mp[g.on == 1] = 50.0
                g.bon[0] = torch.tensor([1, 0, 0])
                g.bp[0, 0], g.bv[0, 0] = torch.tensor([x, -0.9]), torch.tensor([0.0, -1.8])
                g.advance(8)
                assert (g.goals.sum() == 1) == goes_in


def test_faceoff_and_loser_serves():
    """開局球停在中線；失分後球停在失分的人面前"""
    for mode in (M11, M22, MFFA):
        g = Game([mode] * 200, "cpu", 6)
        g.reset()
        on = g.bon == 1
        assert (g.bv == 0).all()
        if mode != MFFA:
            assert (g.bp[..., 1][on] == 0).all()
        h = Game([mode], "cpu", 6)
        h.reset()
        shoot(h, 2)
        b = h.bon[0].bool()
        assert ((h.bp[0, b, 1] >= 0.5 - 1e-6) & (h.bp[0, b, 1] <= 0.6 + 1e-6) & (h.bv[0, b].norm(dim=-1) == 0)).any()


@pytest.mark.parametrize("mode", [M11, M22, MFFA])
def test_seven_seconds_then_opponent_gets_the_puck(mode):
    """球停在同一邊滿 7 秒：1 對 1 換對手開球；2 對 2、混戰算被進一球、由他自己開球，不算進球統計"""
    g = Game([mode] * 200, "cpu", 8)
    g.reset()
    g.mp[g.on == 1] = 50.0                                  # 人都拿走，球自己停著
    g.bon[:, 1:] = 0
    g.bon[:, 0], g.bp[:, 0], g.bv[:, 0] = 1, torch.tensor([0.1, -0.4]), 0.0
    g.t.fill_(0)
    n = 0
    while int(g.fouls.min()) == 0 and n < 500:
        g.advance(1)
        n += 1
        g.mp[g.on == 1] = 50.0
        if mode == MFFA:
            g.bon[:, 1:] = 0
    assert abs(n - HOLD_S * FPS) <= 2 or mode == MFFA and n <= HOLD_S * FPS + 2
    if mode == M11:
        assert (g.bp[:, 0, 1] > 0.4).all() and (g.fouls == 1).all() and (g.lost == 0).all()
    elif mode == M22:
        assert (g.bp[:, 0, 1] < -0.4).all() and (g.lost[:, 0] == 1).all() and (g.lost[:, 2] == 0).all() and (g.goals == 0).all()
    else:
        p, one = g.bp[:, 0], g.fouls == 1
        assert one.float().mean() > 0.9                      # 其他球拿掉後會補球，少數桌會先後滿 7 秒兩次
        assert (g.lost[one].sum(1) == 1).all() and (g.goals == 0).all()
        assert (p[:, 1] < -p[:, 0].abs())[one].float().mean() > 0.95


def test_untouched_opening_ball_goes_to_a_random_side():
    """2 對 2 開局的球沒人碰、停在正中線滿 7 秒：不算誰失分，隨機給一邊開球"""
    g = Game([M22] * 400, "cpu", 4)
    g.reset(0.0, pair=1)
    n = 0
    while int(g.fouls.min()) == 0 and n < 500:
        g.mp[g.on == 1] = 50.0
        g.advance(1)
        n += 1
    down = (g.bp[:, 0, 1] < 0).float().mean().item()
    assert (g.lost == 0).all() and 0.4 < down < 0.6


def test_holding_in_ffa_can_knock_you_out():
    """混戰一直不打球：扣完 3 條命就出局，球改給還在場上的人"""
    g = Game([MFFA] * 50, "cpu", 8)
    g.reset()
    for n in range(int(HOLD_S * FPS) * LIVES + 30):
        g.mp[g.on == 1] = 50.0
        g.bp[:, 0], g.bv[:, 0] = torch.where((g.on[:, 0] == 1)[:, None], torch.tensor([0.1, -0.5]), g.bp[:, 0]), 0.0
        g.bon[:, 1:] = 0
        g.advance(1)
    assert (g.lost[:, 0] == LIVES).all() and (g.on[:, 0] == 0).all() and (g.rew[:, 0] < 0).all()


def test_ball_in_a_knocked_out_players_zone_is_served_again_soon():
    """混戰：球停在出局的人那一區，2 秒就重新開球，不算誰失分；還在場上的人那一區照舊 7 秒"""
    g = Game([MFFA] * 100, "cpu", 9)
    g.reset()
    g.on[:, 2], g.lost[:, 2] = 0, LIVES
    g.bon[:, 1:] = 0
    lost = g.lost.clone()
    for n in range(1, int(HOLD_S * FPS)):
        g.mp[:] = 50.0
        g.bon[:, 1:] = 0
        if n < DEAD_HOLD_S * FPS:
            g.bp[:, 0], g.bv[:, 0] = torch.tensor([0.0, 0.6]), 0.0       # 方向 2 = 對面那一區
            assert (g.fouls == 0).all()
        g.advance(1)
        if n == int(DEAD_HOLD_S * FPS) + 2:
            assert (g.fouls == 1).all() and (g.lost == lost).all()
            p = g.bp[:, 0]
            assert not (p[:, 1] > p[:, 0].abs()).any()                   # 新的球不會又開給出局的人
    assert (g.lost == lost).all()


@pytest.mark.parametrize("ahead,want", [(0, 0), (1, 1), (-2, -1)])
def test_clock_runs_out(ahead, want):
    """計時器到了：進球多的贏，一樣多是平手"""
    for mode in (M11, M22):
        g = Game([mode], "cpu")
        g.reset()
        g.lost[0, 2], g.lost[0, 0] = 3 + max(ahead, 0), 3 + max(-ahead, 0)
        g.t.fill_(int(TIME_LIMIT_S * FPS) - 2)
        g.advance(1)
        assert g.done[0] == 0
        g.advance(2)
        assert g.done[0] == 1 and g.rew[0, 0] == want and g.rew[0].sum() == 0


def test_crease_keeps_mallet_out_of_goal_mouth():
    """打開球門前禁區：三種玩法拚命往球門擠，擊球器也進不去；預設是關的"""
    import os
    import subprocess
    import sys
    code = """
import torch
from src.game import CREASE, RM, NP, Game, rotations
from src.net import rot_to_world
g = Game([i % 3 for i in range(300)], "cpu", seed=5)
g.reset()
rot = rotations(g.mode)
low = 9.0
goal = rot_to_world(torch.tensor([0.0, -1.0]).expand(300, NP, 2), rot)
for i in range(120):
    g.cmd.copy_((goal - g.mp) * 100 + torch.randn(300, NP, 2) * 20)
    g.advance(1)
    d = (g.mp - goal).norm(dim=-1)[(g.on == 1) & (g.done == 0)[:, None]]
    low = min(low, d.min().item())
print("最近", low, CREASE + RM)
assert low > CREASE + RM - 1e-4 and low < CREASE + RM + 0.01
"""
    env = dict(os.environ, HOCKEY="CREASE=0.2", PYTHONUTF8="1", CUDA_VISIBLE_DEVICES="")
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stdout + r.stderr
    from src.game import CREASE
    assert CREASE == 0.0


def test_examiner_tries_really_differ():
    """「往前試打」每次試的手部誤差要不一樣（曾經漏用，等於同一個結果算好幾次）"""
    from src.base import wp
    from src.rules import AIMS, HOMES, k_try
    from src.view import DIM, look
    g = Game([M11] * 40, "cpu", seed=4)
    g.nk.fill_(0.28)
    g.reset(1.0)
    x = look(g, torch.zeros(40, 4, DIM))[:, 0].contiguous()
    out = []
    for seed in (1, 1, 2):
        n = 25 + AIMS + HOMES
        s, c = torch.zeros(40, n), torch.zeros(40, n, 2)
        wp.launch(k_try, dim=(40, n, 1), inputs=[wp.from_torch(x, dtype=wp.float32), 4, 72, wp.from_torch(s, dtype=wp.float32),
                                                         wp.from_torch(c, dtype=wp.vec2), seed, 1, wp.vec4(0.02, 1.0, 0.3, 1.0), wp.vec2(0.4, -0.8), 12,
                                                 wp.from_torch(torch.arange(n).expand(40, -1).int().contiguous(), dtype=wp.int32)],
                  device="cpu")
        out.append(s)
    assert torch.equal(out[0], out[1]) and not torch.equal(out[0], out[2])
