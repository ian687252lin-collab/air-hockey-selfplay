"""正式考試的防呆：不能漏考、不能重考、斷掉能接著考、對手的隨機程度要一樣。"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import exam6, variants  # noqa: E402


@pytest.fixture
def desk(monkeypatch, tmp_path):
    run = tmp_path / "runs" / "x"
    run.mkdir(parents=True), (tmp_path / "reports").mkdir()
    for n in ("final", "m000.8", "m002.0", "m010.0", "short"):
        (run / f"{n}.pt").write_text(n)
    for n, c in (("blind", dict(blind=1)), ("breaker", dict(target="runs/x/final.pt"))):
        (tmp_path / "runs" / n).mkdir(), (tmp_path / "runs" / n / "final.pt").write_text(n), (tmp_path / "runs" / n / "config.json").write_text(json.dumps(c))
    games, power = [], {"off": False}

    def fake(a, b, **k):
        if len(games) == 4 and power["off"]:
            raise RuntimeError("斷電")
        games.append((a, b, k))
        return dict(first=0.5, first_err=0.01, share=0.65, share_err=0.01, win=0.8, median_s=100, seats=[0.25] * 4, seat0=0.5, win0=0.5, limit=0,
                    goals_per_min=2, fouls=0)
    for n, v in dict(ROOT=tmp_path, play=fake, make=lambda x: x, record=lambda *a, **k: None, unsaved=lambda: False).items():
        monkeypatch.setattr(exam6, n, v)

    def go(*more):
        monkeypatch.setattr(sys, "argv", ["exam6", str(run), "--temp", "0", *more])
        exam6.main()
        return (tmp_path / "reports" / f"考試_x_{'正式' if '--official' in more else '預看'}.md").read_text(encoding="utf-8")
    go.games, go.power, go.full, go.run = games, power, ["--official", "--blind", str(tmp_path / "runs/blind/final.pt"), "--breaker", str(tmp_path / "runs/breaker/final.pt"),
                                                      "--early2", str(run / "short.pt")], run
    return go


def test_official_exam_refuses_to_skip_anything(desk, monkeypatch):
    for bad in (["--official"], desk.full[:-2], desk.full + ["--part", "123"], desk.full + ["--modes", "0"]):      # 少了有收尾的 2% 版也算漏考
        with pytest.raises(AssertionError):
            desk(*bad)
    monkeypatch.setattr(exam6, "unsaved", lambda: True)
    with pytest.raises(AssertionError):
        desk(*desk.full)
    assert not desk.games


def test_official_exam_continues_after_a_crash_and_never_repeats(desk):
    desk.power["off"] = True
    with pytest.raises(RuntimeError):
        desk(*desk.full)
    desk.power["off"] = False
    text = desk(*desk.full)
    n = len(desk.games)
    assert n == 3 + 3 + 3 + 3 + 1 + 3 and "沒考完" not in text and text.count("**沒過**") == 5      # 0.65：標準 2 三項、標準 3 的 6.67、破解者
    desk(*desk.full)
    assert len(desk.games) == n                                     # 全部考過，再執行一次不會重考
    (desk.run / "final.pt").write_text("換了一個版本")
    with pytest.raises(AssertionError):
        desk(*desk.full)


def test_wrong_pairing_is_refused(desk):
    """拿打別人的破解者、或其實看得到隊友的來考，都不行"""
    for n, c in (("breaker", dict(target="runs/y/final.pt")), ("blind", dict(blind=0))):
        f = desk.run.parent / n / "config.json"
        old = f.read_text()
        f.write_text(json.dumps(c))
        with pytest.raises(AssertionError):
            desk(*desk.full)
        f.write_text(old)
    assert not desk.games


def test_score_is_kept_even_if_the_log_is_locked(desk, monkeypatch):
    def locked(*a, **k):
        raise PermissionError("紀錄檔正被打開")
    monkeypatch.setattr(exam6, "record", locked)
    desk(*desk.full), desk(*desk.full)
    assert len(desk.games) == 16


def test_only_one_official_exam_at_a_time(desk):
    """看守程式被關掉時考試可能還在跑，之後又開一個：第二個要自己離開，不能打同一項"""
    with open(desk.run.parent / "正式考試.lock", "w") as h:
        exam6.msvcrt.locking(h.fileno(), exam6.msvcrt.LK_NBLCK, 1)
        with pytest.raises(SystemExit):
            desk(*desk.full)
    assert not desk.games
    desk(*desk.full)
    assert len(desk.games) == 16


def test_a_file_someone_is_reading_does_not_stop_the_exam(desk, monkeypatch):
    real, fails = exam6.os.replace, [0]

    def busy(a, b):
        fails[0] += 1
        if fails[0] % 3:
            raise PermissionError("檔案正被打開")
        return real(a, b)
    monkeypatch.setattr(exam6.os, "replace", busy), monkeypatch.setattr(exam6.time, "sleep", lambda s: None)
    text = desk(*desk.full)
    assert len(desk.games) == 16 and "沒考完" not in text
    assert json.loads((desk.run.parent.parent / "reports" / "考試_x_正式.json").read_text(encoding="utf-8"))["還沒考"] == 0


def test_fairness_looks_at_wins_not_only_goals():
    r = dict(seat0=0.51, win0=0.53, limit=0, goals_per_min=2, fouls=0, median_s=100)
    assert "沒過" in exam6.line("5", "公平", 0, 0.02, r) and "沒過" not in exam6.line("5", "公平", 0, 0.02, {**r, "win0": 0.51})
    assert "沒過" in exam6.line("5", "公平", 0, 0.02, {**r, "win0": 0.5, "seat0": 0.47})


def test_every_ai_uses_the_same_randomness(desk):
    desk(*desk.full)
    for a, b, k in desk.games:
        assert a.endswith("@0.0") and (b == "試打" or b.endswith("@0.0"))
        assert k["dly"] == 16 and k["dly_b"] == (6 if b == "試打" or "m000.8" in b or "short" in b else 16)
        assert k["worlds"] == (10000 if "pair" in k else 1000)


def test_preview_says_what_was_not_tested(desk):
    text = desk("--part", "134")
    assert "沒考：看不到隊友的 AI" in text and "沒考：破解者" in text and "6 示範不出包" in text


def test_old_rules_scores_are_not_reused(monkeypatch, tmp_path):
    (tmp_path / "reports").mkdir()
    k = dict(mode=2, seed=1)
    row = lambda rule: f'時間,版本,互打,甲,乙,"{json.dumps(k).replace(chr(34), chr(34) * 2)}","{{""first"": 0.9}}"{rule}\n'
    monkeypatch.setattr(variants, "ROOT", tmp_path), monkeypatch.setattr(variants, "rules_id", lambda: "新")
    monkeypatch.setattr(variants, "stamp", lambda *a: "指紋")
    monkeypatch.setattr(variants, "make", lambda x: x), monkeypatch.setattr(variants, "record", lambda *a, **q: None)
    monkeypatch.setattr(variants, "play", lambda a, b, **q: {"first": 0.1})
    f = tmp_path / "reports" / "考試紀錄.csv"
    for old in (row("") + row(",舊,指紋"), row(",新"), row(",新,別的檔案")):
        f.write_text(old, encoding="utf-8-sig")
        assert variants.cached("互打", "甲", "乙", **k)["first"] == 0.1
    f.write_text(row(",新,指紋"), encoding="utf-8-sig")
    assert variants.cached("互打", "甲", "乙", **k)["first"] == 0.9


def test_even_point_of_the_reaction_curve():
    from src.react import crossing, even_point, say, smooth
    xs = [0, 0.1, 0.2, 0.3]
    assert abs(crossing(xs, [7, 6, 4, 3]) - 0.15) < 1e-9
    assert crossing(xs, [9, 8, 7, 6]) == float("inf") and crossing(xs, [4, 3, 2, 1]) == float("-inf")
    assert smooth([6, 4, 5, 3]) == [6, 4.5, 4.5, 3]                  # 雜訊造成的上下抹平，總和不變
    assert say(float("inf"), 0.6) == "超過 0.60 秒" and say(float("-inf"), 0.6) == "小於 0 秒"
    x, lo, hi = even_point(xs, [7, 6, 4, 3], [0.2] * 4)
    assert lo < x < hi and 0.005 < hi - lo < 0.03


def test_finished_tables_are_not_asked_again():
    """打完的桌子和出局的人不再問選手要怎麼動（最強考官想一次很久），而且每一步都沒有送空的資料"""
    from src.match import Still, play
    from src.rules import Chase
    asked = []

    class Ask(Chase):
        def __call__(self, x):
            asked.append(len(x))
            return super().__call__(x)
    r = play(Ask(), Still(), mode=0, worlds=8, dly=6, seed=3, device="cpu")
    assert min(asked) >= 1 and asked[0] == 8 and asked[-1] < 8, (r, asked[0], asked[-1])
