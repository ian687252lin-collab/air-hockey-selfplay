"""比較幾組練法（練一樣久、其他設定相同）：互打、慢打快、對最強考官、一場多長。

用法：python -m src.variants e_base e_fast e_w512 e_ent     第一個是基準。產出：reports/練法比較.md
每一格都記進 reports/考試紀錄.csv，已經有的不重跑（同一個版本、同樣設定、同樣規則）。
注意：這裡的種子（77）和正式考試（20261229）分開。
"""
import argparse
import csv
import json

from src.base import ROOT
from src.match import make, play, record, rules_id, stamp

SEED, FAST = 77, 6


def cached(note, a, b, **k):
    """考過就直接讀紀錄；規則或視野的數字不一樣、選手檔案換過的舊成績不算"""
    f, key = ROOT / "reports" / "考試紀錄.csv", json.dumps(k, ensure_ascii=False)
    if f.exists():
        for r in csv.reader(open(f, encoding="utf-8-sig")):
            if r[2:6] == [note, a, b, key] and r[7:9] == [rules_id(), stamp(a, b)]:
                return json.loads(r[6])
    r = play(make(a), make(b), **k)
    record(note, a, b, r, **k)
    return r


def txt(r):
    if r["mode"] == 2:
        return f"{r['first']:.0%}（±{r['first_err']:.0%}）"
    return f"{10 * r['share']:.2f}（±{10 * r['share_err']:.2f}）"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+"), p.add_argument("--marks", default="m010.0,m020.0,m030.0,final")
    p.add_argument("--worlds", type=int, default=1000), p.add_argument("--exam", type=int, default=200)
    p.add_argument("--out", default="練法比較"), p.add_argument("--part", default="1234")
    q = p.parse_args()
    f = lambda r, m="final": f"runs/{r}/{m}.pt"
    base, out = q.runs[0], []

    def say(*lines):
        out.extend(lines)
        print("\n".join(lines), flush=True)
        (ROOT / "reports" / f"{q.out}.md").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")

    head = ["| 練法 | 1 對 1（每 10 球進） | 2 對 2（每 10 球進） | 混戰（第一名，平均是 25%） |", "|---|---|---|---|"]
    say(f"# 練法比較（基準：{base}）", "", f"種子 {SEED}；括號是 95% 誤差（只算場數造成的，不含「同樣設定重練一次會差多少」）。")
    if "1" in q.part:
        for m in q.marks.split(","):
            say("", f"## 和同一時間點的基準互打（{m}，各 {q.worlds} 場，兩邊反應都 0.267 秒）", "", *head)
            for r in q.runs[1:]:
                say(f"| {r} | " + " | ".join(txt(cached("練法比較：互打", f(r, m), f(base, m), mode=k, worlds=q.worlds, dly=16, dly_b=16, seed=SEED))
                                             for k in range(3)) + " |")
    if "2" in q.part:
        say("", f"## 慢打快：0.267 秒的各組，打 0.1 秒的基準（各 {q.worlds} 場）", "", *head)
        for r in q.runs:
            say(f"| {r} | " + " | ".join(txt(cached("練法比較：慢打快", f(r), f(base), mode=k, worlds=q.worlds, dly=16, dly_b=FAST, seed=SEED))
                                         for k in range(3)) + " |")
    if "3" in q.part:
        say("", f"## 對最強考官（考官 0.1 秒；1 對 1 {q.exam} 場，其他 {q.exam // 2} 場）", "", *head)
        for r in q.runs:
            say(f"| {r} | " + " | ".join(txt(cached("練法比較：最強考官", f(r), "試打", mode=k, worlds=q.exam // (1 if k == 0 else 2), dly=16, dly_b=FAST,
                                                    seed=SEED)) for k in range(3)) + " |")
    if "4" in q.part:
        say("", "## 自己打自己一場多長（各 300 場）", "", "| 練法 | 1 對 1 | 2 對 2 | 混戰 |", "|---|---|---|---|")
        for r in q.runs:
            c = [cached("練法比較：一場多長", f(r), f(r), mode=k, worlds=300, dly=16, dly_b=16, seed=SEED) for k in range(3)]
            say(f"| {r} | " + " | ".join(f"{z['median_s']:.0f} 秒，打滿 {z['limit']:.1%}，超過 7 秒 {z['fouls']:.1f} 次" for z in c) + " |")


if __name__ == "__main__":
    main()
