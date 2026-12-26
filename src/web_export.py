"""把規則的數字和 AI 的網路匯出到 play/（網頁版：手機和電腦的瀏覽器自己算，不用伺服器、不用網路）。

規則的算法在 play/engine.js（照 src/game.py、src/view.py、src/net.py 一行一行翻過去），數字一律從這裡匯出，不在網頁裡另外寫；
tests/test_web.py 會逐格比對兩邊是不是一樣。
用法：python -m src.web_export          換 AI 就改下面的 LEVELS 再執行一次
產出：play/ai.js（規則數字、評分網路）、play/ai_難度.js（每個難度的 AI，選到才載入）
"""
import base64
import json

import torch

from src import game as g
from src import net, view
from src.base import ROOT
from src.train import NK

# 難度代號、名稱、說明、檔案。最後一個是最強的，「贏的機會」也用它的評分網路
LEVELS = [("easy", "新手", "練 2 分鐘", "models/web/easy.pt"),
          ("mid", "普通", "練 10 分鐘", "models/web/mid.pt"),
          ("hard", "高手", "練 40 分鐘", "models/web/hard.pt"),
          ("best", "大師", "練近 7 小時", "models/web/best.pt")]
CALM = {"best"}                                                 # 這個難度照正式考試固定選最想做的動作，開球也不拖時間（play/engine.js 的 hurry）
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


def rules():
    r = {n: getattr(g, n) for n in RULES} | {n: getattr(view, n) for n in VIEW}
    return r | dict(PATH=list(view.PATH_FRAMES), NK=NK, DIRS=net.DIRS, SPEEDS=list(net.SPEEDS), BINS=net.BINS, VLIM=net.VLIM)


def main():
    out, js = ROOT / "play", lambda x: json.dumps(x, ensure_ascii=False)
    best = load(LEVELS[-1][3])
    files = {"ai.js": f"const RULES={js(rules())};\nconst LEVELS={js([dict(id=i, name=n, sub=s, calm=i in CALM) for i, n, s, _ in LEVELS])};\n"
                      f"const VALUE={js(dict(chance=best.get('chance', {}), vf=pack(best['vf'])))};\nconst AIS={{}};\n"}
    for i, _, _, path in LEVELS:
        files[f"ai_{i}.js"] = f"AIS.{i}={js(pack(load(path)['pi'], 'net.'))};\n"
    for f, s in files.items():
        (out / f).write_text(HEAD + s, encoding="utf-8", newline="\n")
        print(f"{f}：{len(s) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
