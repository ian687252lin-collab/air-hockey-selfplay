"""環境設定：讓 Warp 在中文路徑下也能用。其他程式一律 `from src.base import wp`。

顯示卡編譯器讀不到中文路徑裡的檔案，所以：
1. 標頭檔走英文連結 C:\\Users\\<你>\\hockey（指向這個專案，沒有就自動建）
2. 編譯暫存放系統暫存資料夾
"""
import os
import tempfile
from pathlib import Path

import warp as wp
import warp._src.build as _build
import warp._src.context as _context

ROOT = Path(__file__).resolve().parent.parent
LINK = Path.home() / "hockey"


def _ascii(p) -> bool:
    return str(p).isascii()


def full_speed(pid=0):
    """Windows 會把沒有視窗的背景程式放到省電模式（訓練會慢 5 倍），這裡請它不要。所有程式 import 時都會做；pid = 改別的正在跑的程式"""
    if os.name != "nt":
        return False
    import ctypes

    class Throttle(ctypes.Structure):
        _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = k.OpenProcess.restype = ctypes.c_void_p
    h = ctypes.c_void_p(k.OpenProcess(0x0200, False, pid) if pid else k.GetCurrentProcess())
    t = Throttle(1, 1 | 4, 0)                      # 1 = 執行速度、4 = 計時器精度；0 = 不要限制
    return bool(k.SetProcessInformation(h, 4, ctypes.byref(t), ctypes.sizeof(t))) and bool(k.SetPriorityClass(h, 0x20))        # 一般優先


def setup():
    full_speed()
    home = Path(_build.warp_home)
    if not _ascii(home):
        top = ROOT if home.is_relative_to(ROOT) else home.parents[3]       # 裝著 .venv 的資料夾（在另一個副本裡改程式時，共用原本專案的 .venv）
        if not LINK.exists():
            import _winapi
            _winapi.CreateJunction(str(top), str(LINK))
        via = LINK / home.relative_to(top)
        if not (via / "native" / "builtin.h").exists():
            raise RuntimeError(f"{LINK} 已經存在，但不是這個專案。請把這個專案移到沒有中文的路徑，不要刪掉自己的資料夾")
        _build.warp_home = _context.warp_home = str(via)
    wp.config.kernel_cache_dir = os.path.join(tempfile.gettempdir(), "hockey_warp")
    wp.config.quiet = True
    wp.init()
    # Warp 和 PyTorch 用同一條顯示卡工作佇列，才不會一邊還在寫、另一邊就在讀
    import torch
    if torch.cuda.is_available():
        wp.set_stream(wp.stream_from_torch(torch.cuda.current_stream()), "cuda:0")


setup()
