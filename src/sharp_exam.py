"""手準新版（遊戲裡的「神準」）的正式考試。標準在練之前就寫好，每一項只考一次。

用法：python -m src.sharp_exam 名稱 --breaker runs/破解者/final.pt       正式（種子 20261231，每項 1000 場、公平每種 10000 場）
      python -m src.sharp_exam 名稱 --part r                             只考參考項（沒有門檻，不影響過不過）
      python -m src.sharp_exam 名稱 --part g                             練到一半的每個存檔打「一樣身體的大師」（看上限在哪）
      python -m src.sharp_exam 名稱 --try                                預看：種子 21、場數少，不算成績
兩邊的身體都一樣：手不歪、每秒想 30 次、反應 17 格（0.283 秒；平均反應和「每秒想 15 次、16 格」一樣）。最強的規則對手是 0.1 秒、手也不歪。
產出：reports/考試_手準新版_名稱.md（同名 .json 是原始結果）；每一項也記進 reports/考試紀錄.csv「手準新版…」。中途斷掉再執行一次，會從沒考的接著考。
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

from src.base import ROOT
from src.exam6 import save
from src.game import MODE_NAMES
from src.match import NetAgent, make, play, record, rules_id, unsaved

BODY, FAST = dict(dly=17, nk=0.0), 6                        # 反應：0.283 秒、0.1 秒
NAMES = {"1": "比大師強", "2": "三種玩法都強", "3": "不容易被破解", "4": "公平", "5": "開球不拖時間"}
HOLD_S = 2.0                                                # 開球平均放幾秒以內才算不拖時間
CODE = ("game", "view", "net", "rules", "match")


def plan(name, breaker="", vw=0, part="123456r"):
    """要考的每一項：(標準, 說明, 玩法, 甲, 乙, 門檻, 其他設定)。甲的成績要過門檻；標準 3 的甲是破解者，要低於門檻；r = 參考，沒有門檻"""
    ai = lambda n, f="final": f"runs/{n}/{f}.pt@0"  # noqa: E731
    me, same, out = ai(name), dict(every_b=2, vw_b=vw), []
    if "1" in part:
        out += [("1", "打換成一樣身體的大師", m, me, ai("main_a"), 7.0, same) for m in (0, 1)]
    if "2" in part:
        out += [("2", "打最強的規則對手（0.1 秒，手也不歪）", m, me, "試打", 0.7 if m == 2 else 7.0, dict(dly_b=FAST)) for m in (0, 1, 2)]
    if "3" in part and breaker:
        out.append(("3", "破解者打新版", 0, f"{breaker}@0", me, 6.0, {}))
    if "4" in part:
        out += [("4", "公平", m, me, me, 0.02, dict(pair=1)) for m in (0, 1, 2)]
    if "5" in part:
        out += [("5", "開球放幾秒", m, me, me, HOLD_S, {}) for m in (0, 1)]
    if "r" in part:
        out += [("r", "混戰：打三個換成一樣身體的大師", 2, me, ai("main_a"), None, same)]
        out += [("r", "打遊戲裡的大師（手會歪、每秒想 15 次、0.267 秒）", m, me, ai("main_a"), None, dict(dly_b=16, nk_b=0.28)) for m in (0, 1, 2)]
        out += [("r", f"打換成一樣身體的{z}", 0, me, ai(n), None, same) for z, n in (("第二個正式版", "main_b"), ("第三個正式版", "main_c"), ("第四個正式版", "main_d"))]
        out += [("r", "原本標準 1 的考法：打只練 10 分鐘、反應 0.1 秒、手也不歪的 AI", m, me, ai("z_s10"), None, dict(dly_b=FAST)) for m in (0, 1)]
        out += [("r", "打同樣練法、只練 40 分鐘的", m, me, ai("z_comm"), None, {}) for m in (0, 1) if name != "z_comm"]
    if "g" in part:
        marks = sorted(ROOT.glob(f"runs/{name}/m*.pt"), key=lambda f: float(f.stem[1:]))
        out += [("g", f"練到 {float(f.stem[1:]):.0f} 分的存檔打換成一樣身體的大師", m, ai(name, f.stem), ai("main_a"), None, same) for f in marks for m in (0, 1)]
    return out


def verdict(std, mode, need, r):
    """(寫在表裡的成績, 門檻, 過了嗎)；沒有門檻的不判斷"""
    if std == "5":
        worst = max(c for c in (r["average"], r["behind2"]) if c != "")
        behind = f"，落後 2 分以上 {r['behind2']:.1f} 秒" if r["behind2"] != "" else ""
        return f"平均 {r['average']:.1f} 秒{behind}（{r['serves']} 次）", f"都不到 {need:.0f} 秒", worst < need
    if std == "4":
        seat = r["seats"] if mode == 2 else [r["win0"], 1 - r["win0"]]
        worst = max(abs(x - (0.25 if mode == 2 else 0.5)) for x in seat + ([] if mode == 2 else [r["seat0"]]))
        t = ("第一名 " if mode == 2 else "輸贏 ") + " / ".join(f"{x:.1%}" for x in seat) + ("" if mode == 2 else f"、進球 {r['seat0']:.1%} / {1 - r['seat0']:.1%}")
        return f"{t}；最多偏 {worst:.1%}；一場 {r['median_s']:.0f} 秒、打滿 7 分鐘 {r['limit']:.1%}", "±2%", worst <= need
    v = r["first"] if mode == 2 else 10 * r["share"]
    t = f"第一名 {v:.1%}（±{r['first_err']:.1%}）" if mode == 2 else f"每 10 球進 {v:.2f}（±{10 * r['share_err']:.2f}），一場贏 {r['win']:.0%}"
    if need is None:
        return t, "", None
    return t, ("< " if std == "3" else "≥ ") + (f"{need:.0%}" if mode == 2 else f"{need:.0f}"), v < need if std == "3" else v >= need


def config(run):
    return json.loads((ROOT / "runs" / run / "config.json").read_text(encoding="utf-8"))


def aimed_at(breaker):
    """破解者練的是打誰"""
    t = Path(config(Path(breaker).parent.name).get("target") or "沒有/沒有")
    return t.parent.name


def main():
    p = argparse.ArgumentParser()
    a = p.add_argument
    a("name"), a("--breaker", default=""), a("--part", default="123456r"), a("--try", dest="look", action="store_true")
    q = p.parse_args()
    vw = NetAgent(str(ROOT / f"runs/{q.name}/final.pt"), device="cpu").vw
    seed, n, big = (21, 200, 400) if q.look else (20261231, 1000, 10000)
    items = plan(q.name, q.breaker, vw, q.part)
    f = ROOT / "reports" / f"考試_手準新版_{q.name}{'_預看' if q.look else ''}.md"
    js = f.with_suffix(".json")
    code = "+".join(hashlib.sha1((Path(__file__).parent / f"{x}.py").read_bytes()).hexdigest()[:6] for x in CODE)
    env = {"規則代號": rules_id(), "程式": code, "種子": seed, "場數": n, "檔案": hashlib.sha1((ROOT / f"runs/{q.name}/final.pt").read_bytes()).hexdigest()[:12]}
    done = {}
    if js.exists() and not q.look:
        old = json.loads(js.read_text(encoding="utf-8"))
        assert old["設定"] == env, "這個版本已經用不同的規則、程式或檔案考過，每個版本只能考一次"
        done = old["結果"]
        print(f"接著考：{len(done)} 項已經考過，不會重考", flush=True)
    if not q.look:
        assert not unsaved() and not os.environ.get("HOCKEY"), "正式考試前要先存版本，而且不能暫時換規則"
    if q.breaker:
        assert aimed_at(q.breaker) == q.name, f"破解者練的是打 {aimed_at(q.breaker)}，不是 {q.name}"

    def write():
        rows = {"s": [], "r": [], "g": []}
        for key, x in done.items():
            std, what, mode = key.split("|")
            t, lim, ok = verdict(std, int(mode), x["need"], x["r"])
            rows[std if std in "rg" else "s"].append(f"| {std if std not in 'rg' else ''} {what} | {MODE_NAMES[int(mode)]} | {t} |" + ("" if std in "rg" else f" {lim} | {'過' if ok else '**沒過**'} |"))
        save(js, json.dumps({"設定": env, "結果": done}, ensure_ascii=False, indent=1))
        text = f"# 手準新版的考試：{q.name}（{'預看，不算成績' if q.look else '正式'}）\n\n每項 {n} 場、種子 {seed}（公平每種玩法 {big} 場、種子 {seed + 1}）。兩邊手都不歪、每秒想 30 次、反應 0.283 秒；規則代號 {env['規則代號']}。\n"
        rows["s"] += [f"| {k} {z} | | 還沒考 | | — |" for k, z in NAMES.items() if not any(x.startswith(k + "|") for x in done)]
        if any(x.split("|")[0] in NAMES for x in done):
            text += "\n## 標準\n\n| 標準 | 玩法 | 結果 | 門檻 | 過了嗎 |\n|---|---|---|---|---|\n" + "\n".join(sorted(rows["s"])) + "\n"
        for k, z in (("r", "參考（沒有門檻）"), ("g", "練多久有多強")):
            if rows[k]:
                text += f"\n## {z}\n\n| 項目 | 玩法 | 結果 |\n|---|---|---|\n" + "\n".join(rows[k]) + "\n"
        save(f, text)

    for std, what, mode, x, y, need, more in items:
        key = f"{std}|{what}|{mode}"
        if key in done:
            continue
        if std == "5":
            from src.serve_hold import holds, table
            e = table(holds(q.name, mode, BODY["dly"], BODY["nk"]))
            r = dict(serves=e[0], ahead=e[1], tie=e[2], behind1=e[3], behind2=e[4], average=e[5])
        else:
            k = {"mode": mode, "worlds": big if std == "4" else 500 if std == "g" and not q.look else n, "seed": seed + (std == "4"), **BODY, **more}
            r = play(make(x), make(y), **k)
        done[key] = {"need": need, "r": r}
        write()                                             # 先存成績，記帳失敗（例如紀錄檔正被打開）也不會重考
        if std != "5":
            try:
                record(f"手準新版{'預看' if q.look else '正式'} {'參考' if std == 'r' else '練多久' if std == 'g' else '標準 ' + std}：{what}", x, y, r, **k)
            except OSError as err:
                print(f"這一項沒有記進考試紀錄（{err}），成績在 {js.name}", flush=True)
        t, lim, ok = verdict(std, mode, need, r)
        print(f"{std} {what}，{MODE_NAMES[mode]}：{t}" + ("" if ok is None else f"；門檻 {lim}，{'過' if ok else '沒過'}"), flush=True)


if __name__ == "__main__":
    main()
