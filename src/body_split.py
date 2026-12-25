"""反應快的對手到底佔了什麼便宜？把「看得快」和「手比較準」拆開。

同樣的手（誤差一樣大），反應快的人能更快修正，瞄準就會比較準；所以「反應 0.1 秒的對手」其實有兩個優勢。
第一步用瞄準測驗（src/aim_test.py）找出：反應是別的數字時，手的誤差要多大，準度才和我們的 AI（0.267 秒、誤差 0.28）一樣。
第二步一次只換一樣身體條件，看每 10 球進幾球。

用法：python -m src.body_split runs/甲/final.pt runs/乙/final.pt [--mode 0] [--worlds 1000]
      乙要練過比較大的手誤差（runs/s_10n：0.21～0.63），不然「反應快但手和人一樣準」那格會低估它。
      python -m src.body_split --check    多重複十倍，確認「一樣準」的誤差（約 2 分鐘）→ reports/同樣準的手_確認.csv
產出：reports/同樣準的手.csv（量過就不重量）、reports/反應和手的拆解_甲_對_乙.md；每一格也記進考試紀錄
"""
import argparse
import csv
import sys
from pathlib import Path

from src.base import ROOT
from src.game import FPS, MODE_NAMES, NK

ME, FAST = 16, 6                          # 我們的反應、快對手的反應（格）
TABLE = ROOT / "reports" / "同樣準的手.csv"
GRID = (0.10, 0.14, 0.18, 0.22, 0.28, 0.34, 0.40, 0.46, 0.52, 0.60)


def meet(nks, bits, goal):
    """誤差越大越不準：找準度剛好等於 goal 的誤差（直線內插）；超出範圍回傳 None"""
    for a, b, x, y in zip(nks, nks[1:], bits, bits[1:]):
        if x >= goal >= y:
            return a + (x - goal) / max(x - y, 1e-9) * (b - a)
    return None


def same_hand():
    """{反應幾格: 手的誤差}：每一種反應時間，要多大的誤差才和我們的 AI 一樣準；另外量「誤差不變」時準度是多少"""
    if not TABLE.exists():
        from src.aim_test import run
        goal = run([NK], ME)[0][1]
        rows = []
        for d in (0, 4, 6, 8, 12, 16, 20, 24, 28, 32, 36):
            got = run(list(GRID), d, reps=6, taps=16)
            bits = [g[1] for g in got]
            q = NK if d == ME else meet(GRID, bits, goal)
            rows.append([d, round(d / FPS, 3), round(bits[GRID.index(NK)], 2), "" if q is None else round(q, 3), round(goal, 2)])
            print(rows[-1], flush=True)
        with open(TABLE, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["反應格", "反應秒", "誤差0.28時每秒幾位元", "一樣準時的誤差", "目標每秒幾位元"]), w.writerows(rows)
    with open(TABLE, encoding="utf-8-sig") as f:
        return {int(r["反應格"]): (float(r["一樣準時的誤差"] or "nan"), float(r["誤差0.28時每秒幾位元"])) for r in csv.DictReader(f)}


def check():
    """重複次數少時，「取最好的控制方法」會讓準度偏高；多重複幾次，看平均和看最好成績各算一次一樣準的誤差"""
    from src.aim_test import run
    many = lambda nks, d: [r[:3] for q in nks for r in run([q], d, reps=60, taps=24)]
    me, fast, slow = many([NK], ME)[0], many([NK, 0.38, 0.40, 0.42, 0.44, 0.46], FAST), many([0.12, 0.14, 0.16], ME)
    rows = [["我們", ME / FPS, *me], *(["反應快的", FAST / FPS, *r] for r in fast), *(["我們的手變準", ME / FPS, *r] for r in slow)]
    for i, name in ((1, "看平均"), (2, "看最好成績")):
        q = meet([r[0] for r in fast], [r[i] for r in fast], me[i])
        rows.append([f"{name}：反應快的誤差加到這樣才一樣準", FAST / FPS, q, me[i], ""])
    with open(ROOT / "reports" / "同樣準的手_確認.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["誰", "反應秒", "手的誤差", "平均每秒位元", "最好每秒位元"])
        w.writerows([[round(x, 3) if isinstance(x, float) else x for x in r] for r in rows])
    print(*rows, sep="\n", flush=True)


def cases(slow, fast_same, slow_same):
    """（說明, 我們的反應, 我們的手, 對手的反應, 對手的手）；一次只換一樣"""
    return [("身體完全一樣（都 0.267 秒）", ME, NK, ME, NK),
            ("對手只有看得快，手和我們一樣準", ME, NK, FAST, fast_same),
            ("對手看得快，手也因此比較準（標準 1 的條件）", ME, NK, FAST, NK),
            ("同上，但我們的手也調到和對手一樣準", ME, slow_same, FAST, NK),
            ("身體完全一樣（都 0.1 秒）", FAST, NK, FAST, NK)]


def main():
    from src.variants import cached
    if sys.argv[1:] == ["--check"]:
        return check()
    p = argparse.ArgumentParser()
    p.add_argument("a"), p.add_argument("b"), p.add_argument("--mode", type=int, default=0)
    p.add_argument("--worlds", type=int, default=1000), p.add_argument("--seed", type=int, default=66)
    q = p.parse_args()
    hand = same_hand()
    from src.aim_test import run
    precise = meet(GRID, [g[1] for g in run(list(GRID), ME, reps=6, taps=16)], hand[FAST][1])      # 我們要多準才追上快對手
    A, B = (Path(x).parent.name for x in (q.a, q.b))
    md = [f"# 反應和手的拆解：{A} 對 {B}（{MODE_NAMES[q.mode]}，每格 {q.worlds} 場，種子 {q.seed}，出手不隨機）", "",
          f"瞄準準度：我們 0.267 秒時平均每秒 {hand[ME][1]:.1f} 位元；同樣的手、反應 0.1 秒是 {hand[FAST][1]:.1f} 位元。"
          f"0.1 秒的手誤差要從 {NK} 加到 {hand[FAST][0]:.2f} 才一樣準。", "",
          "| 條件 | 我們的反應／手誤差 | 對手的反應／手誤差 | 每 10 球進 | 一場贏 |", "|---|---|---|---|---|"]
    for name, d, n, db, nb in cases(ME, hand[FAST][0], precise):
        r = cached("反應和手的拆解", f"{q.a}@0", f"{q.b}@0", mode=q.mode, worlds=q.worlds, dly=d, dly_b=db, seed=q.seed, nk=round(n, 3), nk_b=round(nb, 3))
        md.append(f"| {name} | {d / FPS:.3f} 秒／{n:.2f} | {db / FPS:.3f} 秒／{nb:.2f} | {10 * r['share']:.2f}（±{10 * r['share_err']:.2f}） | {r['win']:.0%} |")
        print(md[-1], flush=True)
    (ROOT / "reports" / f"反應和手的拆解_{A}_對_{B}.md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
