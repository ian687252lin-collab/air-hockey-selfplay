"""訓練相關的小檢查。"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.net import BINS, Net, Policy, ValueDist, grow, rot_to_world  # noqa: E402
from src.rules import EXAMINERS  # noqa: E402
from src.view import BALL, BALL2, BASE, DIM, ENT, ENT2, SELF  # noqa: E402


def test_value_distribution_mean_matches_target():
    v = ValueDist("cpu")
    logits = torch.zeros(5, BINS, requires_grad=True)
    y = torch.tensor([-1.0, -0.4, 0.0, 0.33, 1.0])
    opt = torch.optim.Adam([logits], lr=0.3)
    for _ in range(300):
        opt.zero_grad(), v.loss(logits, y).sum().backward(), opt.step()
    assert (v.mean(logits) - y).abs().max() < 0.02


def test_order_of_balls_and_players_does_not_matter():
    x = torch.randn(16, DIM)
    b0, b2 = SELF + 3 * ENT, BASE + 3 * ENT2
    x[:, b0:BASE:BALL] = 1
    e, b = x[:, SELF:b0].view(16, 3, ENT), x[:, b0:BASE].view(16, 3, BALL)
    e2, bb = x[:, BASE:b2].view(16, 3, ENT2), x[:, b2:].view(16, 3, BALL2)
    y = torch.cat([x[:, :SELF], *(z.flatten(1) for z in (e[:, [2, 0, 1]], b[:, [1, 2, 0]], e2[:, [2, 0, 1]], bb[:, [1, 2, 0]]))], 1)
    for past in (0, 1):
        n = Net(7, past=past)
        n.head.weight.data.mul_(100)
        assert torch.allclose(n(x), n(y), atol=1e-4)


def test_grown_net_plays_the_same_until_it_learns():
    """舊的 AI 改成「也看舊畫面」以後，還沒學之前打法完全一樣；舊畫面有接上（權重變了輸出就會變）"""
    old, new, x = Net(7), Net(7, past=1), torch.randn(16, DIM)
    old.head.weight.data.mul_(100)
    new.load_state_dict(grow(old.state_dict()))
    assert torch.allclose(old(x), new(x), atol=1e-5)
    new.ball[0].weight.data[:, -BALL2:] += 1
    x[:, SELF + 3 * ENT] = 1
    assert not torch.allclose(old(x), new(x), atol=1e-3)


def test_fast_sampling_matches_probabilities():
    p = Policy()
    o = torch.randn(p.net.head.out_features)
    a = p.pick(o.expand(200000, -1))
    f = torch.bincount(a, minlength=len(o)) / 200000
    assert (f - o.softmax(0)).abs().max() < 0.004


def test_rotation_round_trip():
    v = torch.tensor([[1.0, 0.0]] * 4)
    w = rot_to_world(v, torch.arange(4))
    assert torch.allclose(w, torch.tensor([[1.0, 0], [0, 1], [-1, 0], [0, -1]]))


def test_examiners_give_valid_commands():
    x = torch.zeros(8, DIM)
    x[:, 9], x[:, 1], x[:, SELF + 3 * ENT] = 1, -0.8, 1
    x[:, SELF + 3 * ENT + 2] = -0.4
    for E in EXAMINERS.values():
        c = E()(x)
        assert c.shape == (8, 2) and not torch.isnan(c).any() and c.norm(dim=-1).max() < 20


def test_night_can_swap_rules():
    """過夜看守：--rules 變成環境變數，其他參數照樣交給訓練程式"""
    from src.night import split_rules
    args, env = split_rules(["--name", "x", "--rules", "VMAX=4,NK=0.28", "--minutes", "5"])
    assert args == ["--name", "x", "--minutes", "5"] and env["HOCKEY"] == "VMAX=4,NK=0.28"


def test_breaker_only_plays_the_target(monkeypatch, tmp_path):
    """--target：對手永遠是指定的那個版本、兩邊身體和考試一樣，而且從它接著練時一開始就是它的複製品"""
    from src import train
    monkeypatch.setattr(train, "ROOT", tmp_path)
    common = ["train", "--worlds", "32", "--steps", "4", "--mb", "64", "--modes", "1,0,0", "--goal", "0.25", "--minutes", "1", "--marks", "1"]
    monkeypatch.setattr(sys, "argv", [*common, "--name", "a", "--million", "0.001"])
    train.Trainer(train.config(), "cpu").run()
    f = str(tmp_path / "runs" / "a" / "final.pt")
    monkeypatch.setattr(sys, "argv", [*common, "--name", "b", "--million", "0.001", "--target", f, "--init", f])
    t = train.Trainer(train.config(), "cpu")
    goal = torch.load(f, weights_only=False)["pi"]
    assert t.old_seat.sum() == 32 and (t.g.dly == train.REACT).all() and (t.g.vm == train.VMAX).all()
    t.run()
    assert len(t.pool) == 1
    for k, v in goal.items():
        assert torch.equal(t.slot_par[k], torch.stack([v] * 4))
    new = torch.load(tmp_path / "runs" / "b" / "final.pt", weights_only=False)["pi"]
    assert any(not torch.equal(new[k], goal[k]) for k in goal)


def test_fast_but_weak_opponents(monkeypatch, tmp_path):
    """--weak：打舊版的桌子有一半是「自己 0.267 秒、對手 0.07～0.13 秒」；--pool_every 多留的舊版有加進去；勝率都是 0～1"""
    from src import train
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train", "--worlds", "96", "--steps", "4", "--mb", "64", "--modes", "2,1,1", "--goal", "0.25", "--goal_ffa", "0.25",
                                      "--minutes", "10", "--marks", "1", "--million", "0.003", "--p_old", "0.5", "--weak", "1", "--pool_every", "5", "--name", "w"])
    t = train.Trainer(train.config(), "cpu")
    old = t.slot >= 0
    assert 0 < t.weak.sum() == old.sum() / 2 and not (t.weak & ~old).any()
    for _ in range(3):
        mine, opp = t.g.dly[t.weak][t.mine[t.weak]], t.g.dly[t.weak][~t.mine[t.weak]]
        assert (mine == train.REACT).all() and opp.min() >= 4 and opp.max() <= 8
        t.bodies(torch.ones(96, dtype=torch.bool))
    t.run()
    assert len(t.pool) == len(t.wr) == len(t.wf) == 1 + 3 + 4      # 一開始、存檔點（0.2、2、10）、多留的（4、5、6、8）
    t.slot_g[:] = torch.tensor([[30.0] * 4, [90.0] * 4])
    t.wf = [0.9, 0.5, 0.1] + [0.0] * 5
    torch.manual_seed(0)
    got = []
    for _ in range(40):
        t.pick_old()
        got += t.slot_v[2:]
    assert got.count(1) > 60                                       # 快的對手挑勢均力敵的


def test_league_practises_slow_against_fast(monkeypatch, tmp_path):
    """--league：陪練的桌子固定是「自己 0.267 秒、對手 0.1 秒」、手和速度照考試，名單裡的每個都會輪到；--carry：次數和學習步伐接著算"""
    from src import train
    monkeypatch.setattr(train, "ROOT", tmp_path)
    common = ["train", "--worlds", "96", "--steps", "4", "--mb", "64", "--modes", "2,1,1", "--goal", "0.25", "--goal_ffa", "0.25", "--minutes", "10"]
    monkeypatch.setattr(sys, "argv", [*common, "--marks", "2", "--million", "0.004", "--name", "a"])
    train.Trainer(train.config(), "cpu").run()
    half, end = (str(tmp_path / "runs" / "a" / f) for f in ("m005.0.pt", "final.pt"))
    start = torch.load(half, weights_only=False)
    monkeypatch.setattr(sys, "argv", [*common, "--marks", "2", "--million", "0.012", "--name", "b", "--p_old", "0.7", "--league", f"{half},{end}", "--target_temp", "0", "--carry", half])
    t = train.Trainer(train.config(), "cpu")
    for k, v in t.pi.state_dict().items():
        assert torch.equal(v, start["raw"][k])
    assert t.total == start["decisions"] and len(t.pool) == 3
    assert torch.allclose(t.pool[1]["net.head.weight"], 100 * torch.load(end, weights_only=False)["pi"]["net.head.weight"])
    fast = t.slot >= 0
    assert 0.6 < fast.float().mean() < 0.75
    for _ in range(3):
        g = t.g
        assert (g.dly[fast][t.mine[fast]] == train.REACT).all() and (g.dly[fast][~t.mine[fast]] == 6).all()
        assert torch.allclose(g.nk[fast], torch.tensor(train.NK)) and torch.allclose(g.vm[fast], torch.tensor(float(train.VMAX))) and g.nk[~fast].std() > 0
        t.bodies(torch.ones(96, dtype=torch.bool))
    seen = set()
    for _ in range(20):
        t.pick_old()
        seen |= set(t.slot_v)
    assert seen == {0, 1, 2}
    t.run()
    rows = (tmp_path / "runs" / "b" / "log.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("分鐘,") and float(rows[-1].split(",")[0]) >= 10
    assert not (tmp_path / "runs" / "b" / "m000.2.pt").exists() and (tmp_path / "runs" / "b" / "m005.0.pt").exists()      # 前面的時間點是上一個版本練的


def test_goals_are_credited_to_the_old_version_on_the_table(monkeypatch):
    from src import train
    monkeypatch.setattr(sys, "argv", ["train", "--worlds", "64", "--steps", "8", "--mb", "64", "--modes", "1,0,0", "--goal", "0.25", "--p_old", "1.0"])
    t = train.Trainer(train.config(), "cpu")
    before = t.g.goals.clone()
    for _ in range(12):
        t.rollout()
    made = (t.g.goals - before).sum(0)
    assert made.sum() > 0 and t.slot_g[1].sum() == made[0] and t.slot_g[0].sum() == made[2]


def test_target_can_be_faster_and_less_random(monkeypatch, tmp_path):
    from src import train
    monkeypatch.setattr(train, "ROOT", tmp_path)
    common = ["train", "--worlds", "32", "--steps", "4", "--mb", "64", "--modes", "1,0,0", "--minutes", "1", "--marks", "1", "--million", "0.001"]
    monkeypatch.setattr(sys, "argv", [*common, "--name", "a"])
    train.Trainer(train.config(), "cpu").run()
    f = str(tmp_path / "runs" / "a" / "final.pt")
    monkeypatch.setattr(sys, "argv", [*common, "--name", "b", "--target", f, "--target_dly", "6", "--target_temp", "0"])
    t = train.Trainer(train.config(), "cpu")
    assert (t.g.dly[:, 0] == train.REACT).all() and (t.g.dly[:, 2] == 6).all()
    x = torch.randn(200, DIM)
    pi, sharp = Policy(), Policy()
    pi.load_state_dict(torch.load(f, weights_only=False)["pi"]), sharp.load_state_dict({k: v[0] for k, v in t.slot_par.items()})
    assert torch.allclose(sharp(x), 100 * pi(x), rtol=1e-3, atol=1e-3)


def test_style_changes_the_score_and_is_zero_in_exams(monkeypatch):
    """--style：愛進攻的進球多算、失球少算；隊友風格一樣；一半的人不偏；考試時看到的那一格是 0"""
    from src import train
    monkeypatch.setattr(sys, "argv", ["train", "--worlds", "400", "--steps", "2", "--mb", "64", "--modes", "1,1,1", "--goal", "0.25", "--goal_ffa", "0.25",
                                      "--style", "0.7"])
    t = train.Trainer(train.config(), "cpu")
    used, two = t.g.used, t.g.mode == train.M22
    assert 0.35 < (t.bias[used] == 0).float().mean() < 0.65 and 0.5 < t.bias.abs().max() <= 0.7
    assert torch.equal(t.bias[two][:, 0], t.bias[two][:, 1]) and torch.equal(t.bias[two][:, 2], t.bias[two][:, 3])
    x, y = t.observe()
    assert torch.equal(x[:, train.STYLE], t.bias.flatten()[t.seat]) and torch.equal(y[:, train.OLD_FLAG], x[:, train.STYLE])
    t.look = train.look(t.g, torch.zeros(400, 4, DIM))
    assert (t.look[..., train.STYLE] == 0).all()
    t.bias[:] = 0.5
    lost = torch.zeros(400, 4, dtype=torch.int32)
    lost[:, 2] = 1                                                 # 上方那隊被進一球
    r = torch.zeros(400 * 4)
    r[t.seat] = t.goal_diff(lost)
    r = r.view(400, 4)[t.g.mode == 0]
    assert (r[:, 0] == 1.5).all() and (r[:, 1] == -0.5).all()
    r = torch.zeros(400 * 4)
    r[t.seat] = t.life_diff(lost, torch.ones(400, 4))
    r = r.view(400, 4)[t.g.mode == 2]
    assert torch.allclose(r, torch.tensor([0.5, 0.5, -0.5, 0.5]))
    t.rollout(), t.learn(0.5)


def test_second_trainer_takes_over_after_the_first_one_saves(tmp_path, monkeypatch):
    """看守程式被強制關掉時，舊的訓練還活著：新的要先請它停，不能兩個一起寫同一組檔案"""
    from src import train
    first, naps = train.only_one(tmp_path / "a"), []

    def nap(s):
        naps.append((tmp_path / "a" / "stop").exists())
        if len(naps) == 3:                                               # 舊的看到要求、存檔、結束
            first.close()
    monkeypatch.setattr(train.time, "sleep", nap)
    second = train.only_one(tmp_path / "a")
    assert naps == [True] * 3 and not (tmp_path / "a" / "stop").exists()
    monkeypatch.setattr(train.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit):
        train.only_one(tmp_path / "a")
    second.close()
