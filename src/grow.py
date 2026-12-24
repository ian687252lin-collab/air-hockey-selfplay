"""從不會到會：同一次訓練留下的每個版本，都打同一個固定對手（只是展示，不算成敗）。

用法：python -m src.grow runs/名稱 --opp 預判 --worlds 300 --temp 0
產出：reports/成長曲線_名稱.csv（畫圖用）；每一點也記進 reports/考試紀錄.csv，考過的不重考
"""
import argparse
import csv
from pathlib import Path

import torch

from src.base import ROOT
from src.game import MODE_NAMES
from src.variants import cached


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run"), p.add_argument("--opp", default="預判"), p.add_argument("--worlds", type=int, default=300)
    p.add_argument("--dly_b", type=int, default=6), p.add_argument("--temp", type=float, default=1.0), p.add_argument("--modes", default="0,1")
    q = p.parse_args()
    run, rows = Path(q.run), []
    for mode in (int(m) for m in q.modes.split(",")):
        for f in [*sorted(run.glob("m*.pt")), run / "final.pt"]:
            minute = torch.load(f, map_location="cpu", weights_only=False)["minute"]
            if any(r[0] == MODE_NAMES[mode] and abs(r[1] - minute) < 0.01 for r in rows):
                continue                                              # 最後一個時間點和 final 是同一個版本
            r = cached("成長曲線", f"{f.as_posix()}@{q.temp}", q.opp, mode=mode, worlds=q.worlds, dly=16, dly_b=q.dly_b, seed=66)
            rows.append([MODE_NAMES[mode], minute, q.opp, round(10 * r["share"], 3), round(10 * r["share_err"], 3), round(r["win"], 3)])
            print(*rows[-1], flush=True)
    with open(ROOT / "reports" / f"成長曲線_{run.name}.csv", "w", newline="", encoding="utf-8-sig") as h:
        csv.writer(h).writerows([["玩法", "分鐘", "固定對手", "每10球進", "誤差", "一場贏"], *rows])


if __name__ == "__main__":
    main()
