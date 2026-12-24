"""過夜訓練的看守程式：斷了自動接著練、記憶體太高就重開、有人用電腦時問要不要讓出來。

用法：python -m src.night --name 名稱 --minutes 420 其他訓練參數……（參數直接交給 src.train）
加 --rules "VMAX=4,RB=0.041" 可以暫時換掉規則數字（同 src/game.py 的 HOCKEY 環境變數）。
加 --queue 檔案：檔案裡一行一組參數，一組接一組跑；跑的時候可以再往檔案後面加，# 開頭的行跳過，練完的不會重跑。
要提早停：雙擊 工具/停止訓練.bat（在 runs/名稱/ 放一個叫 stop 的檔案），會先存檔再停，後面的也不跑；雙擊 工具/繼續訓練.bat 接著練。
排程每 15 分鐘看一次，沒在跑、清單還有沒練完的就自動接著練（重新開機、停電也一樣）。
"""
import ctypes
import os
import shlex
import subprocess
import sys
import time

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MEM_LIMIT, ASK_EVERY, GIVE = 92, 60 * 60, 60 * 60


class MEM(ctypes.Structure):
    _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(f"x{i}", ctypes.c_ulonglong) for i in range(7)]


class IDLE(ctypes.Structure):
    _fields_ = [("n", ctypes.c_uint), ("t", ctypes.c_uint)]


def memory():
    m = MEM()
    m.n = ctypes.sizeof(m)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.load


def idle_seconds():
    i = IDLE()
    i.n = ctypes.sizeof(i)
    ctypes.windll.user32.GetLastInputInfo(ctypes.byref(i))
    return ((ctypes.windll.kernel32.GetTickCount() - i.t) & 0xFFFFFFFF) / 1000


ASK = '''
import tkinter as tk
r = tk.Tk(); r.title("桌上曲棍球 AI 正在訓練"); r.attributes("-topmost", True); r.geometry("420x170+200+200")
ans = [0]; left = [120]
t = tk.Label(r, font=("Microsoft JhengHei UI", 12), justify="left"); t.pack(pady=18)
def go(v): ans[0] = v; r.destroy()
f = tk.Frame(r); f.pack()
tk.Button(f, text="讓出 1 小時", width=14, command=lambda: go(1)).pack(side="left", padx=8)
tk.Button(f, text="繼續訓練", width=14, command=lambda: go(0)).pack(side="left", padx=8)
def tick():
    t.config(text=f"顯示卡正在訓練，電腦可能會變慢。\\n要先讓出來嗎？（{left[0]} 秒後自動繼續訓練）")
    left[0] -= 1
    r.destroy() if left[0] < 0 else r.after(1000, tick)
tick(); r.mainloop(); raise SystemExit(ans[0])
'''


def split_rules(args):
    """把 --rules 拿出來：回傳（交給訓練程式的參數, 環境變數）"""
    args, env = list(args), dict(os.environ)
    if "--rules" in args:
        i = args.index("--rules")
        env["HOCKEY"] = args[i + 1]
        del args[i:i + 2]
    return args, env


def main(args):
    args, env = split_rules(args)
    name = args[args.index("--name") + 1]
    out = ROOT / "runs" / name
    out.mkdir(parents=True, exist_ok=True)
    stop, log = out / "stop", open(out / "night.log", "a", encoding="utf-8")

    def say(s):
        log.write(time.strftime("%m-%d %H:%M:%S ") + s + "\n"), log.flush()

    def start():
        f = open(out / "train.txt", "a", encoding="utf-8")
        return subprocess.Popen([sys.executable, "-X", "utf8", "-m", "src.train", "--resume", *args], cwd=ROOT, env=env,
                                stdout=f, stderr=f, creationflags=0x00000020 | 0x08000000)    # 一般優先、不開視窗

    def finish(p):                                   # 請它存檔後停下來
        stop.touch()
        try:
            p.wait(120)
        except subprocess.TimeoutExpired:
            p.kill()
        stop.unlink(missing_ok=True)

    ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)      # 訓練時不要睡眠
    stop.unlink(missing_ok=True)
    say("開始 " + " ".join(args) + (f"　規則暫時換成 {env['HOCKEY']}" if env.get("HOCKEY") else ""))
    p, ask, asked, fails = start(), None, 0.0, 0
    while True:
        time.sleep(5)
        if p.poll() is not None:
            if stop.exists():
                stop.unlink()
                say("收到停止要求，已存檔")
                return True
            if p.returncode == 0:
                return say("訓練完成")
            fails += 1
            say(f"訓練程式中斷（代碼 {p.returncode}），第 {fails} 次，等 30 秒接著練")
            if fails >= 15:
                return say("中斷太多次，停下來等人看")
            time.sleep(30)
            p = start()
        if memory() > MEM_LIMIT:
            say(f"記憶體用到 {memory()}%，先停 2 分鐘")
            finish(p), time.sleep(120)
            p = start()
        if ask is None and idle_seconds() < 20 and time.time() - asked > ASK_EVERY:
            asked, ask = time.time(), subprocess.Popen([sys.executable, "-X", "utf8", "-c", ASK], creationflags=0x08000000)
        if ask is not None and ask.poll() is not None:
            if ask.returncode == 1:
                say("讓出電腦 1 小時")
                finish(p), time.sleep(GIVE)
                p = start()
                say("接著練")
            ask = None


def queue(path):
    """照檔案一組一組跑，直到沒有還沒跑過的；有人要求停止就整份清單都停"""
    tried = set()
    while True:
        lines = [x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines()]
        todo = [x for x in lines if x and not x.startswith("#") and x not in tried]
        todo = [x for x in todo if not (ROOT / "runs" / x.split("--name ")[1].split()[0] / "final.pt").exists()]
        if not todo:
            return
        tried.add(todo[0])
        if main(shlex.split(todo[0])):
            return


if __name__ == "__main__":
    queue(sys.argv[2]) if sys.argv[1] == "--queue" else main(sys.argv[1:])
