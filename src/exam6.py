"""六條標準裡用電腦對打就能考的五條（1～5），一次考完寫成表。標準 6（示範不出包）另外量。

用法：python -m src.exam6 runs/名稱 --temp 0 --part 1235                 平常預看（種子 11，場數少）
      python -m src.exam6 runs/名稱 --temp 0 --official --blind 看不到隊友.pt --breaker 破解者.pt --early2 有收尾的2%版.pt
正式考試：每一項只考一次，考完一項就存；中途斷掉再執行一次，會從沒考的那一項接著考，考過的不會重考。
產出：reports/考試_名稱_預看.md 或 reports/考試_名稱_正式.md（同名 .json 是原始結果）；每一項也記進 reports/考試紀錄.csv
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from src.base import ROOT
from src.game import MODE_NAMES
from src.match import make, play, record, rules_id, unsaved

FAST, SLOW = 6, 16            # 反應：0.1 秒、0.267 秒
HEAD = ["| 標準 | 玩法 | 結果 | 門檻 | 過了嗎 |", "|---|---|---|---|---|"]


def config():
    p = argparse.ArgumentParser()
    a = p.add_argument
    a("run"), a("--file", default="final.pt"), a("--temp", type=float, default=1.0, help="出手的隨機程度；所有 AI（包括對手）都用同一個")
    a("--part", default="12345"), a("--worlds", type=int, default=300), a("--official", action="store_true")
    a("--blind", default=""), a("--breaker", default=""), a("--modes", default="012")
    a("--early2", default="", help="標準 1 的另一個對手：另外練、有收尾的 2%% 訓練量版本。中途存檔還沒收尾、弱很多，只考它不公平，兩個都要過")
    return p.parse_args()


def plan(q):
    """要考的每一項：(標準, 說明, 玩法, 甲, 乙, 門檻, 其他設定)。甲的成績要過門檻；標準 4 的甲是破解者，要低於門檻"""
    run = Path(q.run)
    ai = lambda f: f"{f}@{q.temp}"
    me = ai(run / q.file)
    early = min((f for f in run.glob("m*.pt") if f.stem != "m002.0"), key=lambda f: float(re.sub("[^0-9.]", "", f.stem)))
    modes, out = [int(m) for m in q.modes], []
    if "1" in q.part:
        out += [("1", f"對只練 2% 的自己（中途存檔 {early.stem}，0.1 秒）", m, me, ai(early), None if m == 2 else 6.0, dict(dly_b=FAST)) for m in modes]
        if q.early2:
            out += [("1", "對只練 2% 訓練量、有收尾的自己（0.1 秒）", m, me, ai(q.early2), None if m == 2 else 6.0, dict(dly_b=FAST)) for m in modes]
    if "2" in q.part:
        out += [("2", "對最強考官（0.1 秒）", m, me, "試打", 0.7 if m == 2 else 7.0, dict(dly_b=FAST)) for m in modes]
    if "3" in q.part and 1 in modes:
        out.append(("3", "兩個打一個（進球 2 倍＝6.67）", 1, me, me, 20 / 3, dict(solo=True)))
        if q.blind:
            out.append(("3", "對看不到隊友的 AI", 1, me, ai(q.blind), 5.5, {}))
            out.append(("3", "（參考）兩個看不到隊友的打一個看不到隊友的", 1, ai(q.blind), ai(q.blind), None, dict(solo=True)))
    if "4" in q.part and q.breaker:
        out.append(("4", "破解者打最終版", 0, ai(q.breaker), me, 6.0, {}))
    if "5" in q.part:
        out += [("5", "公平", m, me, me, 0.02, dict(pair=1)) for m in modes]
    return out


def line(std, what, mode, need, r):
    if std == "5":
        seat = r["seats"] if mode == 2 else [r["seat0"], 1 - r["seat0"]]
        ok = max(abs(x - (0.25 if mode == 2 else 0.5)) for x in seat) <= need
        txt = (f"{' / '.join(f'{x:.1%}' for x in seat)}；打滿 {r['limit']:.1%}、每分鐘進球 {r['goals_per_min']:.1f}、"
               f"每場{'重新開球（滿 7 秒，或停在出局的人那區）' if mode == 2 else '超過 7 秒'} {r['fouls']:.1f} 次")
        lim = "±2%"
    else:
        val = r["first"] if mode == 2 else 10 * r["share"]
        txt = (f"第一名 {val:.1%}（±{r['first_err']:.1%}）" if mode == 2
               else f"每 10 球進 {val:.2f}（±{10 * r['share_err']:.2f}），一場贏 {r['win']:.0%}")
        ok = need is None or (val < need if std == "4" else val >= need)
        lim = "" if need is None else ("< " if std == "4" else "≥ ") + (f"{need:.0%}" if mode == 2 else f"{need:.2f}")
    return f"| {std} {what} | {MODE_NAMES[mode]} | {txt}；一場 {r['median_s']:.0f} 秒 | {lim} | {'—' if need is None else '過' if ok else '**沒過**'} |"


def main():
    q = config()
    kind = "正式" if q.official else "預看"
    seed, n, big = (20261229, 1000, 10000) if q.official else (11, q.worlds, 4 * q.worlds)
    items, name = plan(q), Path(q.run).name
    missing = [w for w, k in (("看不到隊友的 AI（--blind）", q.blind), ("破解者（--breaker）", q.breaker), ("有收尾的 2% 版（--early2）", q.early2)) if not k]
    f = ROOT / "reports" / f"考試_{name}_{kind}.md"
    files = sorted({x.rsplit("@", 1)[0] for it in items for x in it[3:5] if "@" in x})
    env = {"規則代號": rules_id(), "隨機程度": q.temp, "種子": seed, "場數": n,
           "檔案": {Path(x).as_posix(): hashlib.sha1(Path(x).read_bytes()).hexdigest()[:12] for x in files}}
    done = {}
    if q.official:
        assert not missing, f"正式考試不能漏考，還缺：{missing}"
        assert set(q.part) >= set("12345") and set(q.modes) >= set("012"), "正式考試要考全部的標準和玩法"
        assert not unsaved() and not os.environ.get("HOCKEY"), "正式考試前要先存版本，而且不能暫時換規則"
        if f.with_suffix(".json").exists():
            old = json.loads(f.with_suffix(".json").read_text(encoding="utf-8"))
            assert old["設定"] == env, "這個版本已經用不同的規則或檔案考過，每個版本只能考一次"
            done = old["結果"]
            print(f"接著考：{len(done)} 項已經考過，不會重考", flush=True)

    def write():
        rows = [line(s, w, m, need, done[f"{s}|{w}|{m}"]) for s, w, m, _, _, need, _ in items if f"{s}|{w}|{m}" in done]
        rows += [f"| 沒考：{w} | | | | — |" for w in missing] + ["| 6 示範不出包 | | 另外量（雙擊開啟、彩排） | | — |"]
        left = len(items) - len(done)
        f.write_text(f"# 六條標準（{name}/{q.file}，出手隨機程度 {q.temp}，{kind}）\n\n每項 {n} 場、種子 {seed}；標準 5 每種玩法 {big} 場。"
                     f"規則代號 {env['規則代號']}。{f'**還有 {left} 項沒考完。**' if left else ''}\n\n" + "\n".join(HEAD + rows) + "\n",
                     encoding="utf-8", newline="\n")
        f.with_suffix(".json").write_text(json.dumps({"設定": env, "結果": done}, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")

    for std, what, mode, a, b, need, more in items:
        key = f"{std}|{what}|{mode}"
        if key in done:
            continue
        k = {"mode": mode, "worlds": big if std == "5" else n, "dly": SLOW, "dly_b": SLOW, "seed": seed + (std == "5"), **more}
        r = play(make(a), make(b), **k)
        record(f"{kind} 標準{std}：{what}", a, b, r, **k)
        done[key] = r
        write()
        print(line(std, what, mode, need, r), flush=True)


if __name__ == "__main__":
    main()
