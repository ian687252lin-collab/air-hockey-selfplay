"""AI 有沒有在看隊友？同一個 AI，一隊照常、另一隊把畫面裡的隊友遮起來（沒有重新練），2 對 2 打一場。

和標準 3 的「看不到隊友的 AI」不同：那個是從頭就看不到隊友、有機會練出不用看的默契。兩個一起看：
遮起來會變差很多、從頭看不到的卻差不多強 → AI 有在用隊友的位置，但默契可以取代它。

用法：python -m src.hide_test runs/名稱/final.pt [--worlds 1000]      結果記進考試紀錄「遮住隊友」
"""
import argparse

from src.match import NetAgent, play, record, show


def main():
    p = argparse.ArgumentParser()
    p.add_argument("a"), p.add_argument("--worlds", type=int, default=1000), p.add_argument("--seed", type=int, default=78)
    q = p.parse_args()
    see, hide = NetAgent(f"{q.a}@0"), NetAgent(f"{q.a}@0")
    assert not see.blind, "這個 AI 本來就看不到隊友"
    hide.blind = True
    k = dict(mode=1, worlds=q.worlds, dly=16, dly_b=16, seed=q.seed)
    r = play(see, hide, **k)
    record("遮住隊友：看得到的打遮起來的", f"{q.a}@0", f"{q.a}@0", r, **k)
    print(show(r))


if __name__ == "__main__":
    main()
