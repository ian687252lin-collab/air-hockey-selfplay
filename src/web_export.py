"""把規則的數字和 AI 的網路匯出到 play/（網頁版：手機和電腦的瀏覽器自己算，不用伺服器、不用網路）。

規則的算法在 play/engine.js（照 src/game.py、src/view.py、src/net.py 一行一行翻過去），數字一律從這裡匯出，不在網頁裡另外寫；
tests/test_web.py 會逐格比對兩邊是不是一樣。
用法：python -m src.web_export          換 AI 就改下面的 LEVELS 再執行一次
產出：play/ai.js（規則數字）、play/ai_難度.js（每個難度的 AI，選到才載入）、play/ai_value.js（評分網路，可以玩了以後才載入）
"""
import base64
import json

import torch

from src import game as g
from src import net, view
from src.base import ROOT
from src.chance import body
from src.train import NK

# 難度代號、名稱、說明、檔案。「贏的機會」用大師的評分網路（它練過各種反應和手的準度，換身體也估得準）
LEVELS = [("easy", "新手", "練 2 分鐘", "models/web/easy.pt"),
          ("mid", "普通", "練 10 分鐘", "models/web/mid.pt"),
          ("hard", "高手", "練 40 分鐘", "models/web/hard.pt"),
          ("best", "大師", "練近 7 小時", "models/web/best.pt"),
          ("sharp", "神準", "手比人準", "models/web/sharp.pt")]
JUDGE = "models/web/best.pt"
CALM = {"best", "sharp"}                                        # 這個難度照正式考試固定選最想做的動作
HURRY = {"best"}                                                # 開球不拖時間的處理（play/engine.js 的 hurry）
RULES = ("NP NB FPS SUB FPD HIST RB RM GOAL GOAL4 GOAL22 VMAX AMAX E_MALLET E_WALL FRICTION VCAP VSOFT WIN_GOALS LIVES HOLD_S HOLD_COST "
         "DEAD_HOLD_S CREASE FFA_BALLS TIME_LIMIT_S LIMIT_LOSE H RHO RHO_N FAR").split()
VIEW = "SELF ENT BALL NPATH BASE ENT2 BALL2 DIM PAST FUT_SUB".split()
LAYERS = "ball.0 ball.2 ent.0 ent.2 trunk.0 trunk.1 trunk.3 trunk.4 head".split()
HEAD = "// 由 src/web_export.py 自動產生，不要手改\n"


def pack(sd, prefix=""):
    """一個網路 -> 每層的 [輸出, 輸入] 大小，和全部權重（半精度）接在一起的 base64"""
    size, data = [], []
    for k in LAYERS:
        w, b = sd[f"{prefix}{k}.weight"].float().cpu(), sd[f"{prefix}{k}.bias"].float().cpu()
        size.append(list(w.shape) if w.dim() == 2 else [w.shape[0], 0])         # [n, 0] = 正規化層
        data += [w.flatten(), b]
    return dict(size=size, data=base64.b64encode(torch.cat(data).numpy().astype("<f2").tobytes()).decode())


def load(path):
    k = torch.load(ROOT / path, map_location="cpu", weights_only=False)
    assert k["kind"] == "grid" and not k.get("past", 0) and not k["cfg"].get("blind", 0), "網頁版只支援一般的 AI"
    return k


def about(i, name, sub, path):
    """選單和遊戲要知道的：照這個 AI 考試時的身體（反應幾格、手歪多少、每幾格想一次、看畫面的選項）"""
    k = load(path)
    c = k["cfg"]
    dly, nk = body(c)
    fixed = lambda key: c.get(key, -1) >= 0
    knows = dict(dly=[dly, dly] if fixed("dly") else [0, c.get("dly_max", 24)], nk=[nk, nk] if fixed("nk") else [round(NK * .5, 3), round(NK * 1.5, 3)], vm=[c.get("vm_min", .8), 1])
    return dict(id=i, name=name, sub=sub, calm=i in CALM, hurry=i in HURRY, dly=dly, nk=round(nk, 3), every=int(c.get("fpd", g.FPD)),
                vw=int(c.get("view", 0) + 2 * c.get("comm", 0)), knows=knows, million=round(k["decisions"] / 1e6))          # knows：練習過的範圍


def lab():
    """重現實驗的清單和量到的數字（src/web_lab.py 量的）"""
    f = ROOT / "reports" / "網頁實驗.json"
    d = json.loads(f.read_text(encoding="utf-8")) if f.exists() else dict(tests=[], strength={})
    n = {q[0]: about(*q)["million"] for q in LEVELS}
    if n["sharp"] == n["best"]:                                                 # 神準還是替身（用大師的網路、沒重練）時，「重練有多強」不列出來
        d["tests"] = [e for e in d["tests"] if e["id"] != "sharp"]
    return d


def rules():
    r = {n: getattr(g, n) for n in RULES} | {n: getattr(view, n) for n in VIEW}
    return r | dict(PATH=list(view.PATH_FRAMES), NK=NK, DIRS=net.DIRS, SPEEDS=list(net.SPEEDS), BINS=net.BINS, VLIM=net.VLIM)


def main():
    out, js = ROOT / "play", lambda x: json.dumps(x, ensure_ascii=False)
    best = load(JUDGE)
    files = {"ai.js": f"const RULES={js(rules())};\nconst LEVELS={js([about(*q) for q in LEVELS])};\n"
                      f"const LAB={js(lab()['tests'])}, STRENGTH={js(lab()['strength'])};\n"
                      f"const VALUE={js(dict(chance=best.get('chance', {})))};\nconst AIS={{}};\n",
             "ai_value.js": f"VALUE.vf={js(pack(best['vf']))};\n"}
    for i, _, _, path in LEVELS:
        files[f"ai_{i}.js"] = f"AIS.{i}={js(pack(load(path)['pi'], 'net.'))};\n"
    for f, s in files.items():
        (out / f).write_text(HEAD + s, encoding="utf-8", newline="\n")
        print(f"{f}：{len(s) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
