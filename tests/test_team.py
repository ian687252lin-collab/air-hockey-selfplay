"""合作和破解用到的功能：2 打 1、看不到隊友、只跟同一個對手練。"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.game import M22, NP, Game, rotations  # noqa: E402
from src.match import Still, play  # noqa: E402
from src.view import BASE, DIM, ENT, ENT2, SELF, hide_mate, look  # noqa: E402


def test_two_against_one_drops_the_right_seat():
    g = Game([M22] * 8, "cpu", 1)
    g.drop.copy_(torch.tensor([-1, 0, 1, 2, 3, -1, 3, 0]).int())
    g.reset(1.0)
    for w, gone in enumerate((-1, 0, 1, 2, 3, -1, 3, 0)):
        assert g.on[w].tolist() == [int(k != gone) for k in range(NP)]
    x = look(g, torch.zeros(8, NP, DIM))
    e = x[..., SELF:SELF + 3 * ENT].view(8, NP, 3, ENT)
    assert (e[1:5, :, :, 0].sum(-1)[g.on[1:5] == 1] == 2).all()          # 在場的三個人各看到另外兩個人
    for _ in range(40):
        g.cmd.copy_(torch.randn(8, NP, 2) * 3)
        g.advance()
    assert torch.isfinite(g.bp).all() and g.on[1, 0] == 0


def test_random_drop_share():
    g = Game([M22] * 4000, "cpu", 2)
    g.p_drop = 0.25
    g.reset(0.5)
    gone = (g.on == 0).sum(1)
    assert gone.max() == 1 and 0.2 < gone.float().mean() < 0.3
    assert ((g.on == 0).float().mean(0) > 0.04).all()                    # 四個座位都會輪到


def test_solo_match_always_removes_one_from_team_b():
    r = play(Still(), Still(), M22, 8, seed=3, device="cpu", max_s=1, solo=True)
    assert r["matches"] == 8
    i = torch.arange(8)
    gone = 2 * (1 - i % 2) + i // 2 % 2
    assert (gone // 2 != i % 2).all()                                    # 甲隊是 i % 2，少的人一定在另一隊


def test_blind_ai_cannot_tell_where_the_mate_is():
    g = Game([M22] * 30, "cpu", 5)
    g.reset(1.0)
    a = look(g, torch.zeros(30, NP, DIM)).clone()
    mine, other = hide_mate(a[:, 0].clone()), a[:, 0]
    e, e0 = (t[:, SELF:SELF + 3 * ENT].view(30, 3, ENT) for t in (mine, other))
    mate = e0[..., 0] * e0[..., 1] > 0.5
    assert (mate.sum(1) == 1).all() and (e[mate] == 0).all() and torch.equal(e[~mate], e0[~mate])
    assert torch.equal(mine[:, :SELF], other[:, :SELF]) and torch.equal(mine[:, SELF + 3 * ENT:BASE], other[:, SELF + 3 * ENT:BASE])
    p, p0 = (t[:, BASE:BASE + 3 * ENT2].view(30, 3, ENT2) for t in (mine, other))      # 舊畫面裡的隊友也要蓋掉
    assert (p[mate] == 0).all() and (p0[mate] != 0).any() and torch.equal(p[~mate], p0[~mate])
    assert torch.equal(mine[:, BASE + 3 * ENT2:], other[:, BASE + 3 * ENT2:])
    assert rotations(g.mode).shape == (30, NP)


def test_fast_opponents_are_on_one_side(monkeypatch):
    """--p_fast 1：每場一邊 16 格（0.267 秒），另一邊 4～8 格；混戰是一個慢、三個快"""
    from src import train
    monkeypatch.setattr(sys, "argv", ["train", "--worlds", "240", "--modes", "1,1,1", "--p_fast", "1", "--p_old", "0", "--steps", "2"])
    t = train.Trainer(train.config(), "cpu")
    d, m = t.g.dly, t.g.mode
    assert ((d == 16) | ((d >= 4) & (d <= 8))).all()
    slow = (d == 16).sum(1)
    assert (slow[m == 2] == 1).all() and (slow[m == 1] == 2).all() and ((d[m == 0][:, 0] == 16) != (d[m == 0][:, 1] == 16)).all()
    assert (d[m == 1][:, 0] == 16).eq(d[m == 1][:, 1] == 16).all()


def test_queue_skips_finished_and_picks_up_new_lines(tmp_path, monkeypatch):
    from src import night
    ran, f = [], tmp_path / "q.txt"
    monkeypatch.setattr(night, "ROOT", tmp_path)
    (tmp_path / "runs" / "a").mkdir(parents=True)
    (tmp_path / "runs" / "a" / "final.pt").touch()
    f.write_text("# 說明\n--name a --minutes 1\n--name b --minutes 1\n", encoding="utf-8")

    def fake(args):
        ran.append(args[1])
        if args[1] == "b":
            f.write_text(f.read_text(encoding="utf-8") + "--name c --minutes 1\n", encoding="utf-8")
    monkeypatch.setattr(night, "main", fake)
    night.queue(f)
    assert ran == ["b", "c"]
    ran.clear()
    monkeypatch.setattr(night, "main", lambda args: ran.append(args[1]) or True)      # 使用者按了停止：後面的也不能跑
    night.queue(f)
    assert ran == ["b"]


def test_goal_reward_is_zero_sum_and_matches_the_score(monkeypatch):
    """--goal 0.25：1 對 1、2 對 2 每進一球 +0.25、失一球 -0.25，加起來等於比分差；混戰照舊看名次"""
    from src import train
    monkeypatch.setattr(sys, "argv", ["train", "--worlds", "300", "--modes", "1,1,1", "--goal", "0.25", "--p_old", "0", "--p_drop", "0", "--steps", "60"])
    t = train.Trainer(train.config(), "cpu")
    assert torch.allclose(t.gam, torch.where(t.smode == 2, 0.999, 0.995))
    t.g.bv.mul_(3)                                                       # 球快一點，才會有人進球
    t.g.reset(1.0)
    start = t.g.lost.clone()
    t.rollout()
    r, m = t.b["r"].sum(0), t.smode
    never = ~t.b["done"].any(0)                                          # 這段時間沒有打完重來的桌子
    d = 0.25 * t.goal_diff(t.g.lost - start)
    world = torch.arange(300)[:, None].expand(-1, NP).flatten()[t.seat]
    ok = never[world] & (m != 2)
    assert (d[ok] != 0).sum() > 10 and torch.allclose(r[ok], d[ok], atol=1e-5)
    assert abs(t.b["r"][:, m != 2].sum().item()) < 1e-3
    x = t.b["r"][:, m == 2]
    assert ((x == 0) | t.b["end"][:, m == 2]).all()


def test_life_reward_in_free_for_all(monkeypatch):
    """--goal_ffa：混戰每丟一條命，丟的人扣分、其他還在場上的人平分，加起來是 0；出局的人不再得分"""
    from src import train
    monkeypatch.setattr(sys, "argv", ["train", "--worlds", "300", "--steps", "48", "--modes", "1,1,1", "--goal", "0.25", "--goal_ffa", "0.25"])
    t = train.Trainer(train.config(), "cpu")
    assert (t.gam == t.c.gamma_goal).all()
    t.rollout()
    x = t.b["r"][:, t.smode == 2]
    assert (x < 0).sum() > 10 and abs(x.sum().item()) < 1e-3
    lost, on = torch.zeros(300, NP, dtype=torch.int32), torch.ones(300, NP, dtype=torch.int32)
    lost[:, 1], on[:, 3] = 1, 0
    r = torch.zeros(300 * NP)
    r[t.seat] = t.life_diff(lost, on)
    assert torch.equal(r.view(300, NP)[t.g.mode == 2][0], torch.tensor([0.5, -1.0, 0.5, 0.0]))


def test_break_even_point_on_the_reaction_curve():
    from src.react import crossing
    assert abs(crossing([0, 0.1, 0.2, 0.3], [8, 7, 5.5, 4.5]) - 0.25) < 1e-9
    assert crossing([0, 0.1], [8, 7]) == float("inf")         # 整條都贏
    assert crossing([0, 0.1], [4, 3]) == float("-inf")        # 一開始就輸


def test_length_can_be_counted_in_decisions(monkeypatch, tmp_path):
    """--million：練到指定的決定次數才停，不看時鐘；中間的版本和 2% 版也照決定次數存"""
    from src import train
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train", "--name", "x", "--worlds", "64", "--steps", "4", "--mb", "64", "--minutes", "1", "--million", "0.004",
                                      "--marks", "2", "--vm_min", "1"])
    t = train.Trainer(train.config(), "cpu")
    assert (t.g.vm == train.VMAX).all()
    t.run()
    assert 4000 <= t.total < 4600
    assert {f.name for f in (tmp_path / "runs" / "x").glob("*.pt")} == {"m000.0.pt", "m000.5.pt", "m001.0.pt", "final.pt"}
