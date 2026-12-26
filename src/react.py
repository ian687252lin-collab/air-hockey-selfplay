"""研究問題：判斷可以抵多少反應時間？

最終版的反應從 0 調到 0.6 秒，去打「練得比較少、反應 0.1 秒」的自己，每 10 球進幾球；剛好打平（5 球）的那個反應時間，
減掉 0.1 秒，就是「多練的那些判斷」抵得過的反應時間。
對照：打反應 0.1 秒的自己，打平點應該剛好在 0.1 秒附近；不是的話，表示這個量法不可信。

用法：python -m src.react runs/名稱/final.pt --opp "練 10 分鐘=runs/s_10/final.pt" "練 40 分鐘=runs/h_base/final.pt" --temp 0
      加 --fast 12 就是對手反應 0.2 秒（同齡人的平均），檔名會多「_對手0.20秒」
產出：reports/反應時間曲線_名稱.csv（畫圖用）和 .md；每一點也記進 reports/考試紀錄.csv，考過的不重考
"""
import argparse
import csv
import random
from pathlib import Path

from src.base import ROOT
from src.game import FPS, MODE_NAMES
from src.variants import cached

FAST = 6                       # 0.1 秒


def smooth(ys):
    """反應越慢只會越差：把雜訊造成的上上下下抹平（相鄰、順序反了的點取平均）"""
    blocks = []
    for y in ys:
        blocks.append([y, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            (a, n), (b, m) = blocks[-2:]
            blocks[-2:] = [[(a * n + b * m) / (n + m), n + m]]
    return [y for y, n in blocks for _ in range(n)]


def crossing(xs, ys, level=5.0):
    """曲線往下穿過 level 的地方（直線內插）；整條都贏回傳 inf，一開始就輸回傳 -inf"""
    ys = smooth(ys)
    if ys[0] < level:
        return float("-inf")
    for x0, y0, x1, y1 in zip(xs, ys, xs[1:], ys[1:]):
        if y0 >= level > y1:
            return x0 + (y0 - level) / (y0 - y1) * (x1 - x0)
    return float("inf")


def around(ask, n, start, sure=2.0, level=5.0):
    """只量打平點附近的幾點（整條曲線的其他點不影響打平點）：從第 start 點往打平的方向走，直到兩邊都有「差距超過 sure 倍 95% 誤差」的點，或走到底。
    ask(i) 回傳第 i 點的 (每 10 球進幾球, 95% 誤差)；回傳 {第幾點: (y, e)}，一定是連續的一段"""
    got = {start: ask(start)}
    clear = lambda i, side: side * (got[i][0] - level) >= sure * got[i][1]
    while not clear(min(got), 1) and min(got) > 0:
        got[min(got) - 1] = ask(min(got) - 1)
    while not clear(max(got), -1) and max(got) < n - 1:
        got[max(got) + 1] = ask(max(got) + 1)
    return dict(sorted(got.items()))


def even_point(xs, ys, errs, times=2000):
    """打平點和 95% 範圍：每一點照自己的誤差重抽很多次，看打平點會散到哪裡"""
    rnd = random.Random(0)
    many = sorted(crossing(xs, [rnd.gauss(y, e / 1.96) for y, e in zip(ys, errs)]) for _ in range(times))
    return crossing(xs, ys), many[int(times * 0.025)], many[int(times * 0.975)]


def say(x, last):
    return f"超過 {last:.2f} 秒" if x == float("inf") else "小於 0 秒" if x == float("-inf") else f"{x:.3f} 秒"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("me"), p.add_argument("--opp", nargs="+", required=True, help="名稱=檔案")
    p.add_argument("--worlds", type=int, default=500), p.add_argument("--modes", default="0,1"), p.add_argument("--seed", type=int, default=55)
    p.add_argument("--dlys", default="0,4,8,12,16,20,24,28,32,36"), p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--fast", type=int, default=FAST, help="對手反應幾格（6 = 0.1 秒，12 = 0.2 秒）")
    q = p.parse_args()
    name, dlys = Path(q.me).parent.name, [int(d) for d in q.dlys.split(",")]
    xs = [d / FPS for d in dlys]
    opp = [(f"自己（對照，應該是 {q.fast / FPS:.1f} 秒）", q.me), *(o.split("=", 1) for o in q.opp)]
    rows, evens = [], []
    md = [f"# 反應時間曲線（{name}，每點 {q.worlds} 場，種子 {q.seed}，出手隨機程度 {q.temp}）", "",
          f"最終版用不同的反應時間，打反應固定 {q.fast / FPS:.1f} 秒的對手。數字是每 10 球進幾球（95% 誤差）；打平點後面的括號是 95% 範圍（只算場數造成的）。", "",
          "| 玩法 | 對手 | " + " | ".join(f"{x:.2f} 秒" for x in xs) + " | 打平時的反應 |", "|" + "---|" * (len(xs) + 3)]
    for mode in (int(m) for m in q.modes.split(",")):
        for who, f in opp:
            r = [cached("反應時間曲線", f"{q.me}@{q.temp}", f"{f}@{q.temp}", mode=mode, worlds=q.worlds, dly=d, dly_b=q.fast, seed=q.seed) for d in dlys]
            ys, es = [10 * z["share"] for z in r], [10 * z["share_err"] for z in r]
            x, lo, hi = even_point(xs, ys, es)
            rows += [[MODE_NAMES[mode], who, round(a, 4), round(y, 3), round(e, 3), round(z["win"], 4)] for a, y, e, z in zip(xs, ys, es, r)]
            evens.append([MODE_NAMES[mode], who, x, lo, hi])
            md.append(f"| {MODE_NAMES[mode]} | {who} | " + " | ".join(f"{y:.1f}（±{e:.1f}）" for y, e in zip(ys, es))
                      + f" | {say(x, xs[-1])}（{say(lo, xs[-1])}～{say(hi, xs[-1])}） |")
            print(md[-1], flush=True)
    tail = "" if q.fast == FAST else f"_對手{q.fast / FPS:.2f}秒"
    out = ROOT / "reports" / f"反應時間曲線_{name}{tail}"
    for tail, head, data in (("", ["玩法", "對手", "最終版反應秒", "每10球進", "誤差", "一場贏"], rows),
                             ("_打平點", ["玩法", "對手", "打平點秒", "下限", "上限"], evens)):
        with open(f"{out}{tail}.csv", "w", newline="", encoding="utf-8-sig") as h:
            csv.writer(h).writerows([head, *data])
    out.with_name(out.name + ".md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
