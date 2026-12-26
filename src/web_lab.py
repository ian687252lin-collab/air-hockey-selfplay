"""網頁「重現實驗」和「測驗自己」要用的數字：同一個 AI、同樣設定，用電腦版重新量。

用法：python -m src.web_lab            產出：reports/網頁實驗.json、.md（再跑一次 python -m src.web_export 才會進到網頁）
      python -m src.web_lab strength   只重量各個難度互打（測驗自己換算實力用）
- 實驗：每項 1000 場，藍方每 10 球進幾球。設定和網頁一樣：大師、神準每次選最想做的動作，其他難度照練習時的機率出手。
  網頁裡大師還會處理「開球不拖時間」（只遮掉比分、讓它以為球已經停了 5 秒），這裡沒有，對進球比例的影響小於誤差。
- 實力：五個難度兩兩對打（1 對 1，各用自己考試時的身體），用「兩邊實力差多少，進球的機會就差多少」的算法排成一條線，大師 = 0。
"""
import json
import sys

import torch

from src.base import ROOT
from src.match import make, play
from src.web_export import CALM, LEVELS, about

SEED = 401
INFO = {q[0]: about(*q) for q in LEVELS}
FILE = {q[0]: str(ROOT / q[3]) for q in LEVELS}
F, OUT = {16: "0.27", 17: "0.28", 6: "0.10"}, ROOT / "reports" / "網頁實驗"


def tests():
    """標題、玩法、藍、紅、為什麼要看這個。say = 卡片上的名字"""
    best = dict(ai="best", dly=16, nk=.28, every=4, vw=0)
    steady = {**best, "nk": 0.0}
    fast = {**best, "dly": 17, "nk": 0.0, "every": 2}
    sharp = dict(ai="sharp", **{k: INFO["sharp"][k] for k in ("dly", "nk", "every", "vw")})
    return [
        dict(id="practice", title="多練有沒有用", mode=0, blue={**best, "say": "大師"}, red=dict(ai="mid", dly=16, nk=.28, every=4, vw=0, say="普通（只練 10 分鐘）"),
             why="反應和手完全一樣，只差練了多久：大師練的次數是普通的 47 倍。"),
        dict(id="react", title="判斷能抵多少反應", mode=0, blue={**best, "say": "大師，反應 0.27 秒"}, red=dict(ai="mid", dly=6, nk=.28, every=4, vw=0, say="普通，反應 0.10 秒"),
             why="這是我們的研究問題。對手反應快了 0.17 秒，練得再久也追不回來。"),
        dict(id="hand", title="手準不準差多少", mode=0, blue={**steady, "say": "大師，手不歪"}, red={**best, "say": "大師，手和人差不多"},
             why="同一個 AI，只差手會不會歪。人的手一定會歪，所以考試用會歪的。"),
        dict(id="often", title="想得比較勤", mode=0, blue={**fast, "say": "大師，每秒想 30 次"}, red={**steady, "say": "大師，每秒想 15 次"},
             why="兩邊手都不歪、平均反應一樣（想得勤的那邊故意慢 1/60 秒），只差多久決定一次。"),
        dict(id="talk", title="隊友會溝通", mode=1, blue={**best, "vw": 3, "say": "會溝通的大師"}, red={**best, "say": "不溝通的大師"},
             why="溝通＝隊友直接告訴你它現在在哪、正要往哪動；球和對手一樣要等反應時間才看得到。"),
        dict(id="sharp", title="手準的新版有多強", mode=0, blue={**sharp, "say": "神準"}, red={**fast, "say": "大師，換成同樣的身體"},
             why="兩邊都手不歪、每秒想 30 次，看重新練過以後強了多少。"),
    ]


def agent(ai):
    return make(FILE[ai] + ("@0" if ai in CALM else ""))


def measure(e, games=1000):
    a, b = e["blue"], e["red"]
    r = play(agent(a["ai"]), agent(b["ai"]), mode=e["mode"], worlds=games, dly=a["dly"], dly_b=b["dly"], nk=a["nk"], nk_b=b["nk"], every=a["every"], every_b=b["every"], vw=a["vw"], vw_b=b["vw"], seed=SEED)
    return {**e, "share": round(10 * r["share"], 2), "err": round(10 * r["share_err"], 2), "games": games, "seconds": round(r["median_s"])}


def strength(games=600):
    """每兩個難度互打的進球數 -> 一條線上的實力（對數勝算，大師 = 0）"""
    ids, rows = [q[0] for q in LEVELS], []
    for i, a in enumerate(ids):
        for b in ids[:i]:
            p, q = INFO[a], INFO[b]
            r = play(agent(a), agent(b), mode=0, worlds=games, dly=p["dly"], dly_b=q["dly"], nk=p["nk"], nk_b=q["nk"], seed=SEED + 1)
            rows.append((i, ids.index(b), r["share"], r["share_err"]))
            print(f"{INFO[a]['name']} 打 {INFO[b]['name']}：每 10 球進 {10 * r['share']:.2f}（±{10 * r['share_err']:.2f}）", flush=True)
    s = torch.zeros(len(ids), requires_grad=True)
    i, j, share = (torch.tensor([q[n] for q in rows]) for n in range(3))
    opt = torch.optim.LBFGS([s], max_iter=200, line_search_fn="strong_wolfe")

    def loss():
        opt.zero_grad()
        e = torch.nn.functional.binary_cross_entropy_with_logits(s[i] - s[j], share.float()) + 1e-4 * (s * s).sum()
        e.backward()
        return e
    opt.step(loss)
    zero = s[ids.index("best")].item()
    return {n: round(v - zero, 3) for n, v in zip(ids, s.tolist())}, [(ids[a], ids[b], round(10 * c, 2), round(10 * d, 2)) for a, b, c, d in rows]


def main():
    f = OUT.with_suffix(".json")
    old = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    out = dict(tests=old.get("tests", []))
    if "strength" not in sys.argv:
        out["tests"] = []
        for e in tests():
            out["tests"].append(measure(e))
            print(f"{e['title']}：{out['tests'][-1]['share']:.2f}（±{out['tests'][-1]['err']:.2f}）", flush=True)
    out["strength"], out["pairs"] = strength()
    print(out["strength"])
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    name = {q[0]: q[1] for q in LEVELS}
    md = ["# 網頁「重現實驗」的數字", "", "`python -m src.web_lab` 量的，每項 1000 場，和網頁用同樣的 AI 和設定；5 = 一樣強。", "", "| 實驗 | 藍 | 紅 | 每 10 球藍進 |", "|---|---|---|---|",
          *(f"| {e['title']}（{'2 對 2' if e['mode'] else '1 對 1'}） | {e['blue']['say']} | {e['red']['say']} | {e['share']:.2f}（±{e['err']:.2f}） |" for e in out["tests"]),
          "", "# 五個難度互打（1 對 1，各 600 場，用各自考試時的身體）", "", "| 誰 | 打誰 | 每 10 球進 |", "|---|---|---|", *(f"| {name[a]} | {name[b]} | {c:.2f}（±{d:.2f}） |" for a, b, c, d in out["pairs"]),
          "", "換算成一條線（大師 = 0，數字越大越強）：" + "、".join(f"{name[k]} {v:+.2f}" for k, v in out["strength"].items())]
    OUT.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
