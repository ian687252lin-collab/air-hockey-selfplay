"""網頁「重現實驗」和「測驗自己」要用的數字。

用法：python -m src.web_lab            產出：reports/網頁實驗.json、.md（再跑一次 python -m src.web_export 才會進到網頁）
      python -m src.web_lab tests      只重做「重現實驗」（幾秒，數字都從考試紀錄讀）
      python -m src.web_lab strength   只重量各個難度互打（測驗自己換算實力用，約 5 分鐘）
- 實驗：每項的條件和報告裡的某一場考試完全一樣，數字直接從 reports/考試紀錄.csv 讀，所以報告和網頁寫的一定相同。兩邊都固定選最想做的動作，和考試一樣
  （平常給人玩的時候，新手、普通、高手照練習時的機率出手，會弱一點）。網頁裡大師還會處理「開球不拖時間」，考試時沒有，對進球比例的影響小於誤差。
- 實力：五個難度兩兩對打（1 對 1，各用自己考試時的身體），用「兩邊實力差多少，進球的機會就差多少」的算法排成一條線，大師 = 0。
"""
import csv
import json
import sys

import torch

from src.base import ROOT
from src.match import make, play
from src.web_export import CALM, LEVELS, about

SEED = 401
INFO = {q[0]: about(*q) for q in LEVELS}
FILE = {q[0]: str(ROOT / q[3]) for q in LEVELS}
OUT = ROOT / "reports" / "網頁實驗"
SHARP = None                                                    # 手準新版的正式考試在考試紀錄裡的（說明開頭、甲、乙）；None = 還沒考，現場打


def tests():
    """標題、玩法、藍、紅、為什麼要看這個；say = 卡片上的名字；quote = 考試紀錄裡的哪一場（說明開頭、甲、乙）"""
    best = dict(ai="best", dly=16, nk=.28, every=4, vw=0, calm=True)
    fast = {**best, "dly": 17, "nk": 0.0, "every": 2}
    sharp = dict(ai="sharp", calm=True, **{k: INFO["sharp"][k] for k in ("dly", "nk", "every", "vw")})
    mid = dict(ai="mid", dly=16, nk=.28, every=4, vw=0, calm=True)
    A, M = "main_a", "s_10"
    return [
        dict(id="practice", title="多練有沒有用", mode=0, blue={**best, "say": "大師"}, red={**mid, "say": "普通（只練 10 分鐘）"}, quote=("每個條件值幾球：練多久 打練 10 分鐘的 s_10", A, M),
             why="反應和手完全一樣，只差練了多久：大師練的次數是普通的 47 倍。"),
        dict(id="react", title="判斷能抵多少反應", mode=0, blue={**best, "say": "大師，反應 0.27 秒"}, red={**mid, "dly": 6, "say": "普通，反應 0.10 秒"}, quote=("正式 標準1：對只練 2% 訓練量、有收尾的自己", A, M),
             why="這是我們的研究問題。對手反應快了 0.17 秒，大師多練 47 倍也補不回來。"),
        dict(id="faster", title="反應快一點點差多少", mode=0, blue={**best, "dly": 12, "say": "大師，反應 0.20 秒"}, red={**best, "say": "大師，反應 0.27 秒"}, quote=("每個條件值幾球：反應 0.2 秒", A, A),
             why="同一個 AI，只把反應調快 0.067 秒。和上面的「多練有沒有用」比比看，哪個進得多。"),
        dict(id="hand", title="手準不準差多少", mode=0, blue={**best, "nk": 0.0, "say": "大師，手不歪"}, red={**best, "say": "大師，手和人差不多"}, quote=("每個條件值幾球：手 完全不歪", A, A),
             why="同一個 AI，只差手會不會歪。人的手一定會歪，所以除了神準，我們的 AI 都用會歪的手。"),
        dict(id="often", title="想得比較勤", mode=0, blue={**best, "dly": 17, "every": 2, "say": "大師，每秒想 30 次"}, red={**best, "say": "大師，每秒想 15 次"}, quote=("每個條件值幾球：想得勤 每秒 30 次", A, A),
             why="平均反應一樣（想得勤的那邊故意慢 1/60 秒），只差多久決定一次。好處很小。"),
        dict(id="talk", title="隊友會溝通", mode=1, blue={**best, "vw": 3, "say": "會溝通的大師"}, red={**best, "say": "不溝通的大師"}, quote=("每個條件值幾球：隊友 隊友互相溝通", A, A),
             why="溝通＝隊友直接告訴你它現在在哪、正要往哪動；球和對手一樣要等反應時間才看得到。"),
        dict(id="sharp", title="重新練過的「神準」有多強", mode=0, blue={**sharp, "say": "神準"}, red={**fast, "say": "大師，換成同樣的身體"}, quote=SHARP,
             why="兩邊的身體一樣（手不歪、每秒想 30 次），只差有沒有用這個身體重新練過。"),
    ]


def agent(ai):
    return make(FILE[ai] + ("@0" if ai in CALM else ""))


def measure(e):
    """有寫 quote 就從考試紀錄讀那一場（同一個檔案、同樣條件）；沒有就現場打 1000 場"""
    a, b, q = e["blue"], e["red"], e.pop("quote")
    if q:
        with open(ROOT / "reports" / "考試紀錄.csv", encoding="utf-8-sig") as f:
            name = lambda x: x.replace("\\", "/").removeprefix("runs/").split("/final.pt")[0]
            rows = [r for r in csv.DictReader(f) if r["說明"].startswith(q[0]) and (name(r["甲"]), name(r["乙"])) == q[1:] and json.loads(r["設定"])["mode"] == e["mode"]]
        r, k = json.loads(rows[-1]["結果"]), json.loads(rows[-1]["設定"])
        games = k["worlds"]
        assert (k["dly"], k.get("dly_b", k["dly"])) == (a["dly"], b["dly"]) and (k.get("nk", .28), k.get("nk_b", k.get("nk", .28))) == (a["nk"], b["nk"]), f"{e['title']}：和考試紀錄的條件不一樣"
    else:
        games = 1000
        r = play(make(FILE[a["ai"]] + "@0"), make(FILE[b["ai"]] + "@0"), mode=e["mode"], worlds=games, dly=a["dly"], dly_b=b["dly"], nk=a["nk"], nk_b=b["nk"], every=a["every"], every_b=b["every"], vw=a["vw"], vw_b=b["vw"], seed=SEED)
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
    if "tests" in sys.argv:
        out["strength"], out["pairs"] = old["strength"], old["pairs"]
    else:
        out["strength"], out["pairs"] = strength()
    print(out["strength"])
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    name = {q[0]: q[1] for q in LEVELS}
    md = ["# 網頁「重現實驗」的數字", "", "`python -m src.web_lab` 從考試紀錄整理的，每項 1000 場，和報告是同一場考試；5 = 一樣強。", "", "| 實驗 | 藍 | 紅 | 每 10 球藍進 |", "|---|---|---|---|",
          *(f"| {e['title']}（{'2 對 2' if e['mode'] else '1 對 1'}） | {e['blue']['say']} | {e['red']['say']} | {e['share']:.2f}（±{e['err']:.2f}） |" for e in out["tests"]),
          "", "# 五個難度互打（1 對 1，各 600 場，用各自考試時的身體）", "", "| 誰 | 打誰 | 每 10 球進 |", "|---|---|---|", *(f"| {name[a]} | {name[b]} | {c:.2f}（±{d:.2f}） |" for a, b, c, d in out["pairs"]),
          "", "換算成一條線（大師 = 0，數字越大越強）：" + "、".join(f"{name[k]} {v:+.2f}" for k, v in out["strength"].items())]
    OUT.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
