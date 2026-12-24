"""分析程式怎麼判斷「誰碰球、一次進攻」：開局第一次進攻要算、碰幾格黏在一起只算一下、自己打進自己的門不算對方的進攻。"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import variants  # noqa: E402
from src.attack import Attack  # noqa: E402
from src.game import FAR, RB, RM, Game  # noqa: E402
from src.match import stamp  # noqa: E402


def table(mode, ball, speed, mallets):
    """一桌、一顆球，擊球器放在指定位置不動（沒寫的放很遠）"""
    g = Game([mode], "cpu", 1)
    g.reset(0.0)
    g.bp[0, 0], g.bv[0, 0] = torch.tensor(ball), torch.tensor(speed)
    for k in range(2 * (mode + 1)):
        g.mp[0, k] = torch.tensor(mallets.get(k, (FAR, FAR)))
    g.on[0] = torch.tensor([int(k in mallets) for k in range(4)])
    g.cmd.zero_()
    return g, Attack(g)


def watch(g, s, frames):
    seen = dict(start=[], won=0, own=0, fresh=[], foul=0)
    for _ in range(frames):
        s.step()
        seen["start"] += [int(s.start[0])] * int(s.start[0] >= 0)
        seen["fresh"] += [int(s.who[0])] * int(s.fresh[0])
        seen["won"] += int(s.won[0])
        seen["own"] += int(s.goal[0] >= 0 and not s.won[0])
        seen["foul"] += int(s.foul[0])
        if s.goal[0] >= 0:
            break
    return seen


@pytest.mark.parametrize("mode,shooter,team", [(0, 0, 0), (0, 1, 1), (1, 1, 0), (1, 2, 1)])
def test_a_shot_from_the_centre_line_counts_as_one_attack(mode, shooter, team):
    up = 1.0 if team == 0 else -1.0
    g, s = table(mode, (0.0, 0.0), (0.0, -1.0 * up), {shooter: (0.0, -(RB + RM + 0.01) * up)})      # 球從中線彈到擊球器再射出去
    g.mv[0, shooter] = torch.tensor((0.0, 0.0))
    g.cmd[0, shooter] = torch.tensor((0.0, 3.0 * up))
    seen = watch(g, s, 200)
    assert seen["start"] == [team] and seen["won"] == 1 and seen["own"] == 0
    assert seen["fresh"] and set(seen["fresh"]) == {shooter}


def test_own_goal_is_not_an_attack():
    g, s = table(0, (0.0, -0.8), (0.0, 0.0), {0: (0.0, -0.8 + RB + RM)})       # 把球往自己的門推
    g.cmd[0, 0] = torch.tensor((0.0, -2.0))
    seen = watch(g, s, 200)
    assert seen["start"] == [] and seen["won"] == 0 and seen["own"] == 1


def test_ball_bouncing_back_ends_the_attack():
    g, s = table(0, (0.3, -0.3), (0.0, 3.0), {0: (0.3, -0.3 - RB - RM + 0.001)})
    g.cmd[0, 0] = torch.tensor((0.0, 1.0))
    first = watch(g, s, 100)                                      # 碰到對面的牆彈回來，路上沒有別人碰到
    assert first["start"] == [0] and int(s.open[0]) == 0
    g.cmd[0, 0] = torch.tensor((0.0, -3.0))
    while g.bp[0, 0, 1] > -0.02:
        s.step()
    assert int(s.open[0]) == -1 and s.goal[0] < 0


def test_every_goal_belongs_to_an_attack_or_is_an_own_goal():
    g = Game([1] * 300, "cpu", 3)
    g.reset(0.0)
    s, had, all_, won, start = Attack(g), 0, 0, 0, 0
    torch.manual_seed(0)
    for _ in range(300):
        aim = (g.bp[:, :1] - g.mp) * 6 + torch.randn_like(g.mp)
        g.cmd.copy_(aim.clamp(-4, 4))
        for _ in range(4):
            s.step()
            all_, won, start = all_ + int((s.goal >= 0).sum()), won + int(s.won.sum()), start + int((s.start >= 0).sum())
    assert all_ == int(g.goals.sum()) > 50 and 0 < won <= min(all_, start)


def test_retrained_file_with_the_same_name_is_examined_again(monkeypatch, tmp_path):
    import src.match as match
    (tmp_path / "reports").mkdir()
    (tmp_path / "a.pt").write_text("第一次練"), (tmp_path / "b.pt").write_text("對手")
    played = []
    for m in (variants, match):
        monkeypatch.setattr(m, "ROOT", tmp_path)
    monkeypatch.setattr(match, "unsaved", lambda: False)
    monkeypatch.setattr(variants, "make", lambda n: n)
    monkeypatch.setattr(variants, "play", lambda a, b, **k: played.append(1) or dict(share=len(played)))
    go = lambda: variants.cached("試", "a.pt@0", "b.pt", mode=0)
    assert go() == go() == dict(share=1) and len(played) == 1
    (tmp_path / "a.pt").write_text("同一個名字重練")
    assert go() == dict(share=2) and stamp("試打") == stamp("預判") != stamp("still")


def test_copied_games_go_on_exactly_like_the_original():
    """往前試打用的複製：歷史畫面也一樣，沒有誤差時接下來走得和原本一模一樣"""
    from src.lookahead_gain import copies, summary
    g = Game([0] * 40, "cpu", 3)
    g.nk.fill_(0.0)
    g.reset(1.0)
    cmd = lambda t, n: torch.sin(torch.arange(n * 8).view(n, 4, 2) * 1.3 + t) * 3
    for t in range(20):
        g.cmd.copy_(cmd(t, 40)), g.advance()
    idx = torch.tensor([5, 5, 17, 39])
    h = copies(g, idx)
    from src.view import DIM, look
    assert torch.equal(look(h, torch.zeros(4, 4, DIM)), look(g, torch.zeros(40, 4, DIM))[idx])
    for t in range(10):
        g.cmd.copy_(cmd(t, 40)), h.cmd.copy_(cmd(t, 40)[idx])
        g.advance(), h.advance()
    keep = (g.goals.sum(1) + g.fouls)[idx] == h.goals.sum(1) + h.fouls                 # 中途重新開球的位置是隨機的，不比
    same = g.t[idx] == h.t
    ball = (g.bp[idx] - h.bp).abs().flatten(1).amax(1) < 1e-5
    assert keep.all() and same.all() and ball.float().mean() >= 0.75
    # 公平版：重新抽過反應時間裡的事，慢的那個人看到的還是一樣（快的那個人就會看到不同的）
    f = Game([0] * 2, "cpu", 4)
    f.nk.fill_(0.3), f.dly.fill_(6)
    f.dly[:, 0] = 16
    f.reset(1.0)
    for t in range(20):
        f.cmd.copy_(cmd(t, 2)), f.advance()
    many = copies(f, torch.zeros(50, dtype=torch.long))
    for t in range(4):
        many.cmd.copy_(cmd(t, 1).expand(50, 4, 2)), many.advance()
    v = look(many, torch.zeros(50, 4, DIM))
    assert (v[:, 0] - v[:1, 0]).abs().max() < 1e-5 < (v[:, 1] - v[:1, 1]).abs().max()
    # 每個動作其實一樣好時，不能量出「有比較好」；真的有好的動作就量得到
    x = torch.randn(500, 8, 64)
    gain, e = summary(x, torch.ones(500, dtype=torch.bool))
    assert abs(gain.mean()) < 2 * e
    x[:, 3] += 1
    assert 0.95 < summary(x, torch.ones(500, dtype=torch.bool))[0].mean() < 1.05
