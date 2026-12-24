"""考官互打，看三檔有沒有越來越強。用法：python -m src.exam_rules --worlds 400 --mode 0"""
import argparse

from src.match import DEV, play, show
from src.rules import Chase, LookAhead, Predict

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--worlds", type=int, default=400), p.add_argument("--mode", type=int, default=0)
    p.add_argument("--device", default=DEV), p.add_argument("--dly", type=int, default=6)
    q = p.parse_args()
    for name, a, b in (("預判 對 追球", Predict(), Chase()), ("試打 對 預判", LookAhead(), Predict()),
                       ("試打 對 追球", LookAhead(), Chase())):
        print(name, show(play(a, b, q.mode, q.worlds, q.dly, device=q.device)), flush=True)
