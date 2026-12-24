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
    for n in ("final", "m000.8", "m002.0", "m010.0", "blind", "breaker", "short"):
        (run / f"{n}.pt").write_text(n)
    games, power = [], {"off": False}

    def fake(a, b, **k):
        if len(games) == 4 and power["off"]:
            raise RuntimeError("斷電")
        games.append((a, b, k))
        return dict(first=0.5, first_err=0.01, share=0.65, share_err=0.01, win=0.8, median_s=100, seats=[0.25] * 4, seat0=0.5, limit=0,
                    goals_per_min=2, fouls=0)
    for n, v in dict(ROOT=tmp_path, play=fake, make=lambda x: x, record=lambda *a, **k: None, unsaved=lambda: False).items():
        monkeypatch.setattr(exam6, n, v)

    def go(*more):
        monkeypatch.setattr(sys, "argv", ["exam6", str(run), "--temp", "0", *more])
        exam6.main()
        return (tmp_path / "reports" / f"考試_x_{'正式' if '--official' in more else '預看'}.md").read_text(encoding="utf-8")
    go.games, go.power, go.full, go.run = games, power, ["--official", "--blind", str(run / "blind.pt"), "--breaker", str(run / "breaker.pt"),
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
