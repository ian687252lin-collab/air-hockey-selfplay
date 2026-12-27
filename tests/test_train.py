"""訓練相關的小檢查。"""
import copy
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


def test_breaker_against_several_targets(monkeypatch, tmp_path):
    """--target 給好幾個版本：每張桌子的對手真的是那一個，四個（或輪流的六個）都打得到，破解者自己不會混進去"""
    from src import train
    monkeypatch.setattr(train, "ROOT", tmp_path)
    common = ["train", "--worlds", "32", "--steps", "4", "--mb", "64", "--modes", "1,0,0", "--goal", "0.25", "--minutes", "1", "--marks", "1", "--million", "0.001"]
    files = []
    for i in range(6):
        monkeypatch.setattr(sys, "argv", [*common, "--name", f"a{i}", "--seed", str(i)])
        train.Trainer(train.config(), "cpu").run()
        files.append(str(tmp_path / "runs" / f"a{i}" / "final.pt"))
    want = [torch.load(f, weights_only=False)["pi"] for f in files]
    for n in (4, 6):
        monkeypatch.setattr(sys, "argv", [*common, "--name", f"b{n}", "--target", ",".join(files[:n]), "--init", files[0]])
        t, seen = train.Trainer(train.config(), "cpu"), set()
        for _ in range(3):
            assert t.slot_v == [(4 * t.turn + i) % n for i in range(4)] and len(t.pool) == n
            for i, j in enumerate(t.slot_v):
                assert all(torch.equal(t.slot_par[k][i], v) for k, v in want[j].items())
            seen |= set(t.slot_v)
            t.pick_old()
        assert seen == set(range(n))
        t.run()
        assert len(t.pool) == n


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


def test_hunter_follows_the_newest_self(monkeypatch, tmp_path):
    """--hunt：破解者的對手永遠是現在的自己（每次選最想做的）；自己 1 對 1 的前兩個位置永遠是現在的破解者；練滿一段就多留一個、從現在的自己重新開始；中斷後接得起來"""
    from src import train
    monkeypatch.setattr(train, "ROOT", tmp_path)
    common = ["train", "--worlds", "192", "--steps", "4", "--mb", "64", "--modes", "2,1,1", "--goal", "0.25", "--goal_ffa", "0.25", "--minutes", "10", "--marks", "1", "--dly", "17", "--nk", "0", "--fpd", "2"]
    monkeypatch.setattr(sys, "argv", [*common, "--million", "0.002", "--name", "a"])
    train.Trainer(train.config(), "cpu").run()
    f = str(tmp_path / "runs" / "a" / "final.pt")
    more = [*common, "--million", "0.02", "--name", "b", "--init", f, "--foes", f, "--olds", f, "--p_foes", "0.5", "--hunt", "32", "--hunt_million", "0.0005", "--hunt_times", "2"]
    monkeypatch.setattr(sys, "argv", more)
    t = train.Trainer(train.config(), "cpu")
    assert t.n_foes == 2 and len(t.pool) == 4 and t.K == 8 and t.h.c.worlds == 32 and (t.h.g.mode == 0).all()
    same = lambda a, b: all(torch.equal(a[k], v) for k, v in b.items())
    old = copy.deepcopy(t.pool[2])                                 # 「過去的自己」裡的第一個：後面插進新的破解者以後還要在
    for n in range(1, 7):
        t.pick_old(), t.rollout(), t.learn(0.1)
        me, before = copy.deepcopy(t.h.calm(t.ema.state_dict())), t.seg
        t.chase(tmp_path)
        assert same(t.h.pool[0], me) and all(torch.equal(t.h.slot_par[k][i], v) for k, v in me.items() for i in range(4))
        assert t.slot_v[:2] == [0, 0] and all(torch.equal(t.slot_par[k][i], t.pool[0][k]) for k in t.pool[0] for i in (0, 1))
        assert t.n_foes == 2 + t.seg and len(t.pool) == len(t.wr) == len(t.wf) == 4 + t.seg and same(t.pool[t.n_foes], old)
        if t.seg > before:
            assert same(t.h.pi.state_dict(), t.pi.state_dict()) and t.h0 == t.h.total      # 重新開始
    assert t.seg >= 2 and len((tmp_path / "hunt.csv").read_text(encoding="utf-8").splitlines()) == t.seg
    t.save_state(tmp_path / "s.pt", 3.0)
    u = train.Trainer(train.config(), "cpu")
    assert u.load_state(tmp_path / "s.pt") == 3.0 and (u.n_foes, u.seg, u.h0, u.h.total, len(u.pool)) == (t.n_foes, t.seg, t.h0, t.h.total, len(t.pool))
    assert same(u.h.pi.state_dict(), t.h.pi.state_dict())
    u.run()
    assert (tmp_path / "runs" / "b" / "final.pt").exists()


def test_foes_only_play_one_on_one(monkeypatch, tmp_path):
    """--foes：陪練的破解者只當 1 對 1 的對手；2 對 2、混戰只打過去的自己。每張桌子的對手真的照那個位置的權重出手；越難打贏的抽越多"""
    from src import train
    monkeypatch.setattr(train, "ROOT", tmp_path)
    common = ["train", "--worlds", "192", "--steps", "4", "--mb", "64", "--modes", "2,1,1", "--goal", "0.25", "--goal_ffa", "0.25", "--minutes", "10", "--marks", "1", "--dly", "17", "--nk", "0", "--fpd", "2"]
    monkeypatch.setattr(sys, "argv", [*common, "--million", "0.002", "--name", "a"])
    train.Trainer(train.config(), "cpu").run()
    f = str(tmp_path / "runs" / "a" / "final.pt")
    monkeypatch.setattr(sys, "argv", [*common, "--million", "0.004", "--name", "b", "--init", f, "--foes", f"{f},{f}", "--olds", f, "--p_foes", "0.5", "--p_old", "0.25"])
    t = train.Trainer(train.config(), "cpu")
    one = t.g.mode == 0
    assert len(t.pool) == 4 and t.n_foes == 2 and t.K == 8
    assert (t.slot[one] >= 0).float().mean() == 0.5 and 0.2 < (t.slot[~one] >= 0).float().mean() <= 0.25
    assert t.slot[one].max() == 3 and t.slot[~one][t.slot[~one] >= 0].min() == 4 and (t.g.dly == 17).all()
    t.wr = [0.1, 0.9, 0.5, 0.5]
    torch.manual_seed(0)
    first, last = [], []
    for _ in range(60):
        t.pick_old()
        first += t.slot_v[:4]
        last += t.slot_v[4:]
    assert set(last) == {2, 3} and first.count(0) > 3 * first.count(1) > 0
    # 把 8 個位置的權重都改成「一定選第 i 個動作」，看每個座位是不是照自己桌子的那個位置出手
    for k, v in t.slot_par.items():
        v.zero_()
    for i in range(8):
        t.slot_par["net.head.bias"][i][10 * i] = 50
    t.rollout()
    a = t.b["a"][0]
    assert (a[t.old_seat] == 10 * t.sslot[t.old_seat]).all() and t.old_seat.sum() > 0
    assert not t.b["ok"][:, t.old_seat].any()
    t.run()
    assert len(t.pool) == 4 + 3 and all(0 <= w <= 1 for w in t.wr)      # 名單 4 個，加上 0.2、2、10 三個存檔點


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


def test_next_goal_ends_the_story(monkeypatch):
    """--next：1 對 1、2 對 2 進球 +1、失球 -1，而且後面的球不算進來；時間到就當作原本估的分數；混戰照舊"""
    from src import train
    monkeypatch.setattr(sys, "argv", ["train", "--worlds", "240", "--steps", "24", "--mb", "512", "--modes", "2,1,1", "--goal", "0.25", "--goal_ffa", "0.25",
                                      "--next", "1", "--fpd", "2", "--p_old", "0"])
    t = train.Trainer(train.config(), "cpu")
    late = t.g.mode == train.M22
    t.g.t[late] = int(train.TIME_LIMIT_S * train.FPS) - 10                                # 2 對 2 的桌子再 10 格就打滿 7 分鐘
    before = t.g.t[~late].clone()
    t.rollout()
    assert (t.g.t[~late] - before).max() == 2 * 24                                        # 每次決定走 2 格
    r, end, v, two = t.b["r"], t.b["end"], t.b["v"][:-1], (t.smode != train.MFFA).expand(24, -1)
    goal = two & (r.abs() == 1)
    assert goal.sum() > 10 and end[goal].all() and ((r == 0) | goal | end)[two].all()
    over = two & end & ~goal
    assert over.sum() >= 4 * late.sum() - goal.sum() and torch.equal(r[over], v[over])
    assert (t.b["r"][~two].abs() < 0.8).all() and (t.gam[t.smode != train.MFFA] == 1).all() and (t.gam[t.smode == train.MFFA] < 1).all()
    b0 = {k: v.clone() for k, v in t.b.items()}
    adv, last = torch.zeros_like(r), 0                                                    # 自己算一次「比預期好多少」：進球以後的事不能傳回來
    for i in reversed(range(24)):
        live = ~end[i]
        last = r[i] + t.gam * t.b["v"][i + 1] * live - t.b["v"][i] + t.gam * 0.95 * live * last
        adv[i] = last
    g = goal.nonzero()[0]
    assert abs(adv[g[0], g[1]] - (r[g[0], g[1]] - v[g[0], g[1]])) < 1e-6
    t.learn(0.5)
    assert all(torch.equal(b0[k], t.b[k]) for k in b0)


def test_warm_up_only_trains_the_critic_and_body_options_are_kept(monkeypatch, tmp_path):
    """--warm：一開始只練評分；--fpd、--view、--comm 存進設定、考試照用；從舊的 AI 接著練時，隊友溝通那兩格一開始不影響打法"""
    from src import train
    import src.match as M
    monkeypatch.setattr(train, "ROOT", tmp_path)
    common = ["train", "--worlds", "32", "--steps", "4", "--mb", "64", "--modes", "1,2,1", "--minutes", "1", "--marks", "1", "--goal", "0.25", "--goal_ffa", "0.25"]
    monkeypatch.setattr(sys, "argv", [*common, "--million", "0.001", "--name", "a"])
    train.Trainer(train.config(), "cpu").run()
    f = str(tmp_path / "runs" / "a" / "final.pt")
    old = torch.load(f, weights_only=False)["raw"]
    monkeypatch.setattr(sys, "argv", [*common, "--million", "0.001", "--name", "b", "--init", f, "--fpd", "2", "--view", "1", "--comm", "1", "--dly", "17", "--nk", "0",
                                      "--vm_min", "1", "--warm", "1", "--next", "1"])
    t = train.Trainer(train.config(), "cpu")
    assert (t.g.vw == 3).all() and (t.g.dly == 17).all() and (t.g.nk == 0).all() and (t.g.vm == train.VMAX).all() and t.own == (17, 0.0)
    x = torch.randn(64, DIM)
    y = x.clone()
    y[:, [SELF + i * ENT + j for i in range(3) for j in (12, 13)]] = 0
    ref = Policy()
    ref.load_state_dict(old)
    assert torch.allclose(t.pi(x), ref(y), atol=1e-6)
    start, critic = {k: v.clone() for k, v in t.pi.state_dict().items()}, {k: v.clone() for k, v in t.vf.state_dict().items()}
    t.run()
    assert all(torch.equal(v, start[k]) for k, v in t.pi.state_dict().items())             # 整段都還在暖身：策略不變
    assert any(not torch.equal(v, critic[k]) for k, v in t.vf.state_dict().items())
    a, b = M.NetAgent(str(tmp_path / "runs" / "b" / "final.pt@0"), device="cpu"), M.NetAgent(f + "@0", device="cpu")
    assert (a.every, a.vw, b.every, b.vw) == (2, 3, 4, 0)
    seen = []
    look = train.look
    monkeypatch.setattr(M, "look", lambda g, v, *z: (seen.append((g.vw.clone(), g.mode.clone())), look(g, v, *z))[1])
    M.play(a, b, mode=1, worlds=4, dly=17, nk=0.0, max_s=0.2, device="cpu")
    vw = seen[0][0]
    assert sorted(vw.flatten().tolist()) == [0] * 8 + [3] * 8 and (vw[:, 0] == vw[:, 1]).all() and (vw[:, 2] == vw[:, 3]).all()


def test_without_the_ball_path_the_net_cannot_see_it(monkeypatch, tmp_path):
    """--no_path：練完以後，球路那 17 格怎麼變都不影響動作；其他格照樣學得到"""
    from src import train
    import src.match as M
    monkeypatch.setattr(train, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", ["train", "--worlds", "32", "--steps", "4", "--mb", "64", "--modes", "1,2,1", "--minutes", "1", "--marks", "1", "--goal", "0.25", "--goal_ffa", "0.25",
                                      "--million", "0.002", "--name", "p", "--no_path", "1", "--p_old", "0.5"])
    t = train.Trainer(train.config(), "cpu")
    start = t.pi.net.ball[0].weight.clone()
    t.run()
    k = torch.load(str(tmp_path / "runs" / "p" / "final.pt"), weights_only=False)
    for w in (k["raw"]["net.ball.0.weight"], k["pi"]["net.ball.0.weight"], k["vf"]["ball.0.weight"]):
        assert (w[:, 7:24] == 0).all() and (w[:, :7] != 0).any() and (w[:, 24:] != 0).any()
    assert not torch.equal(k["raw"]["net.ball.0.weight"][:, :7], start[:, :7])
    p = M.NetAgent(str(tmp_path / "runs" / "p" / "final.pt@0"), device="cpu").pi
    x = torch.randn(64, DIM)
    y = x.clone()
    for b in range(3):
        o = SELF + 3 * ENT + b * 25
        y[:, o + 7:o + 24] = torch.randn(64, 17)
    assert torch.allclose(p(x), p(y), atol=1e-6)
