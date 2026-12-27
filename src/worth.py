"""每個條件值幾球：同一個「大師」（第一個正式版）自己打自己，一次只換一樣條件，看每 10 球進幾球。

用法：python -m src.worth            產出：reports/每個條件值幾球.csv、.md（每一場都記進 reports/考試紀錄.csv）
      python -m src.worth main_b     換第二個正式版當「大師」，只量「多練 47 倍」和「反應快 0.067 秒」，看結論是不是剛好那一次練得好；產出 reports/每個條件值幾球_main_b.csv
- 基準：反應 16 格（0.267 秒）、手的誤差 0.28、每 4 格想一次（每秒 15 次）。兩邊都固定選最想做的動作，和正式考試一樣。
- 每項 1000 場、同樣的開局換邊各打一次（種子 411）；5 = 沒差。誤差只算場數的運氣。
- 「想得勤」扣掉了反應：每 2 格想一次時，決定平均早 1 格做出來，所以反應多給 1 格（17 格）；每 8 格的少給 2 格（14 格）。
- 「練多久」是大師打練得少的版本，身體完全一樣；每種練三個（只差亂數），三個都打，再取平均。
"""
import csv
import math
import sys

from src.base import ROOT
from src.match import make, play, record

BASE, SEED, OUT = dict(dly=16, nk=0.28, every=4, vw=0), 411, ROOT / "reports" / "每個條件值幾球"
MASTER = "runs/main_a/final.pt@0"
# 哪一類、說明、大師這邊改什麼、哪些玩法要量
CHANGES = [
    ("反應", "0.1 秒", dict(dly=6), (0, 1)), ("反應", "0.2 秒（同齡人平均）", dict(dly=12), (0, 1)), ("反應", "0.4 秒", dict(dly=24), (0, 1)),
    ("手", "完全不歪", dict(nk=0.0), (0, 1)), ("手", "歪一半", dict(nk=0.14), (0, 1)), ("手", "歪 1.5 倍", dict(nk=0.42), (0, 1)),
    ("想得勤", "每秒 30 次", dict(every=2, dly=17), (0, 1)), ("想得勤", "每秒 7.5 次", dict(every=8, dly=14), (0, 1)),
    ("隊友", "隊友互相溝通", dict(vw=3), (1,)),
]
LESS = [("2 分鐘", ("s_2", "s_2_r1", "s_2_r2")), ("3 分鐘", ("s_3", "s_3_r1", "s_3_r2")), ("5 分鐘", ("s_5", "s_5_r1", "s_5_r2")), ("10 分鐘", ("s_10", "s_10_r1", "s_10_r2")),
        ("40 分鐘", ("h_base", "h_base1", "h_big"))]
MODES = ("1 對 1", "2 對 2")


def one(what, other, mode, worlds=1000, me=MASTER, **change):
    """大師（換了 change 這些條件）打 other（照基準的身體）"""
    a = {**BASE, **change}
    k = dict(mode=mode, worlds=worlds, dly=a["dly"], dly_b=BASE["dly"], nk=a["nk"], nk_b=BASE["nk"], seed=SEED, every=a["every"], every_b=BASE["every"], vw=a["vw"], vw_b=BASE["vw"])
    r = play(make(me), make(other), **k)
    record(f"每個條件值幾球：{what}", me, other, r, **k)
    return 10 * r["share"], 10 * r["share_err"]


def again(name):
    """換一個正式版，只量最重要的那兩項"""
    me, rows = f"runs/{name}/final.pt@0", []
    for m in (0, 1):
        x, e = one("反應 0.2 秒（同齡人平均）", me, m, me=me, dly=12)
        rows.append((name, "反應 0.2 秒", MODES[m], f"{x:.3f}", f"{e:.3f}", ""))
        got = [one(f"練多久 打練 10 分鐘的 {n}", f"runs/{n}/final.pt@0", m, me=me) for n in LESS[3][1]]
        rows.append((name, "對手只練 10 分鐘", MODES[m], f"{sum(x for x, _ in got) / 3:.3f}", f"{math.sqrt(sum(e * e for _, e in got)) / 3:.3f}", "、".join(f"{x:.2f}" for x, _ in got)))
        print(*rows[-2:], sep="\n", flush=True)
    with open(OUT.with_name(f"{OUT.name}_{name}.csv"), "w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows([("誰", "改什麼", "玩法", "每10球進", "誤差", "三個對手各自"), *rows])


def main():
    rows = []
    for kind, say, change, modes in CHANGES:
        for m in modes:
            x, e = one(f"{kind} {say}", MASTER, m, **change)
            rows.append((kind, say, MODES[m], x, e, ""))
            print(f"{kind} {say} {MODES[m]}：{x:.2f}（±{e:.2f}）", flush=True)
    for say, runs in LESS:
        for m in (0, 1):
            got = [one(f"練多久 打練 {say}的 {n}", f"runs/{n}/final.pt@0", m) for n in runs]
            xs = [x for x, _ in got]
            rows.append(("練多久", f"對手只練 {say}", MODES[m], sum(xs) / 3, math.sqrt(sum(e * e for _, e in got)) / 3, "、".join(f"{x:.2f}" for x in xs)))
            print(f"打練 {say}的 {MODES[m]}：{rows[-1][3]:.2f}（±{rows[-1][4]:.2f}；{rows[-1][5]}）", flush=True)
    with open(OUT.with_suffix(".csv"), "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["類別", "改什麼", "玩法", "每10球進", "誤差", "三個對手各自"])
        w.writerows((k, s, m, f"{x:.3f}", f"{e:.3f}", each) for k, s, m, x, e, each in rows)
    md = ["# 每個條件值幾球", "", "同一個「大師」自己打自己，一次只換一樣（`python -m src.worth`，每項 1000 場，種子 411）。5 = 沒差。「練多久」每種對手各練三個，括號裡是三個各自的成績。", "",
          "| 類別 | 大師這邊改成 | 玩法 | 每 10 球進 |", "|---|---|---|---|", *(f"| {k} | {s} | {m} | {x:.2f}（±{e:.2f}{'；' + each if each else ''}） |" for k, s, m, x, e, each in rows)]
    OUT.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    again(sys.argv[1]) if len(sys.argv) > 1 else main()
