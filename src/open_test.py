"""標準 6：從打開到能玩要幾秒、不用網路、連續開 10 次有沒有出錯。

用法：python -m src.open_test            產出：reports/開啟測試.md、.csv
      python -m src.open_test --window   另外量「叫出瀏覽器」：產出 reports/開啟測試_視窗.csv（螢幕上會跳出 10 次 Chrome 視窗）
每一次都開全新的 Edge（沒有任何暫存），切斷網路，打開 play/index.html（就是「開始玩.bat」打開的那一頁），
按「開始比賽」，用滑鼠跟著球打完一整場 2 分鐘的比賽。任何錯誤訊息、想連網路、沒有跑出結果畫面，都算出錯。
--window：執行和「開始玩.bat」同樣的動作（只是指定 Chrome 和一個全新的臨時設定檔，不碰原本開著的分頁），
量到螢幕上出現遊戲視窗為止，量完只關掉自己開的那一個。
"""
import argparse
import csv
import ctypes
import datetime
import os
import subprocess
import tempfile
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

from src.base import ROOT

LEVELS = ("easy", "mid", "hard", "best", "sharp")
MODES = ("1 對 1", "2 對 2", "4 人混戰")
# 滑鼠跟著最近的球左右移動，球近了就往前打；和真人一樣是經過頁面的滑鼠事件
MOUSE = """() => { const b = g.bon.findIndex(Boolean); if (b < 0) return null;
  let i = b; g.bp.forEach((p, k) => { if (g.bon[k] && p[1] < g.bp[i][1]) i = k });
  const near = g.bp[i][1] < -.15, r = cv.getBoundingClientRect(), x = near ? g.bp[i][0] : g.bp[i][0] * .4, y = near ? g.bp[i][1] + .02 : -.8;
  return [r.left + cx + x * U, r.top + cy - y * U] }"""


def once(edge, mode, level, full=True):
    """開一次、玩一場。full=False 時只確認能玩就好（給測試用）"""
    bad, t0 = [], time.perf_counter()
    b = edge.launch(channel="msedge")
    page = b.new_context(offline=True, viewport={"width": 1500, "height": 860}).new_page()
    page.on("pageerror", lambda e: bad.append(f"程式錯誤：{e}"))
    page.on("console", lambda m: bad.append(f"錯誤訊息：{m.text}") if m.type == "error" else None)
    page.on("request", lambda r: bad.append(f"想連網路：{r.url}") if r.url.startswith(("http", "ws")) else None)
    page.goto((ROOT / "play" / "index.html").as_uri())
    page.wait_for_function("ready && state == 'menu'")
    menu = time.perf_counter() - t0
    page.click(f"#modes button[data-v='{mode}']"), page.click(f"#levels button[data-v='{level}']"), page.click("#mins button[data-v='2']")
    page.click("#go")
    page.wait_for_function("state == 'play' && tick > 0")            # 倒數「3、2、1」（約 2 秒）結束，球動了
    ready = time.perf_counter() - t0
    page.evaluate("() => { window.frames_ = 0; window.from_ = [performance.now(), g.t]; const f = () => { window.frames_++; requestAnimationFrame(f) }; f() }")
    limit = time.perf_counter() + (200 if full else 3)
    fps = 0.0
    while time.perf_counter() < limit and page.evaluate("state") == "play":
        at = page.evaluate(MOUSE)
        if at:
            page.mouse.move(*at)
        fps = page.evaluate("1000 * frames_ / (performance.now() - from_[0])")
        time.sleep(0.03)
    end = page.evaluate("state")
    if full and end != "over":
        bad.append(f"沒有打到結果畫面（停在 {end}）")
    took = page.evaluate("state == 'over' ? clockOf((g.t - stats.from) / FPS) : ''")
    said = page.evaluate("document.querySelector('#title').textContent")
    b.close()
    return dict(打開到選單=round(menu, 2), 打開到能玩=round(ready, 2), 每秒幾張畫面=round(fps), 結果=said, 打了多久=took, 出錯="；".join(bad))


def titles():
    """現在螢幕上看得到的視窗標題"""
    out, u = [], ctypes.windll.user32
    kind = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)

    def each(h, _):
        if u.IsWindowVisible(ctypes.c_void_p(h)):
            t = ctypes.create_unicode_buffer(256)
            u.GetWindowTextW(ctypes.c_void_p(h), t, 256)
            out.append(t.value)
        return True
    u.EnumWindows(kind(each), None)
    return out


def window():
    """從命令視窗叫出 Chrome，到螢幕上出現遊戲的視窗，要幾秒"""
    exe = next(p for k in ("ProgramFiles", "ProgramFiles(x86)", "LocalAppData") for p in [Path(os.environ[k]) / "Google/Chrome/Application/chrome.exe"] if p.exists())
    assert not any("桌上曲棍球 AI" in t for t in titles()), "已經有遊戲視窗開著，先關掉再量"
    rows = []
    for i in range(10):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            t0 = time.perf_counter()
            subprocess.run(["cmd", "/c", "start", "", str(exe), f"--user-data-dir={d}", "--no-first-run", "--no-default-browser-check", str(ROOT / "play" / "index.html")], check=True)
            while not any("桌上曲棍球 AI" in t for t in titles()) and time.perf_counter() - t0 < 60:
                time.sleep(0.02)
            rows.append([i + 1, round(time.perf_counter() - t0, 2)])
            print(*rows[-1], flush=True)
            time.sleep(1)
            mine = f"Get-CimInstance Win32_Process -Filter \"Name='chrome.exe'\" | Where-Object {{ $_.CommandLine -like '*{Path(d).name}*' }} | ForEach-Object {{ Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }}"
            subprocess.run(["powershell", "-NoProfile", "-Command", mine], check=False)
            time.sleep(2)
    with open(ROOT / "reports" / "開啟測試_視窗.csv", "w", newline="", encoding="utf-8-sig") as h:
        csv.writer(h).writerows([["第幾次", "雙擊到視窗出現秒"], *rows])


def main():
    q = argparse.ArgumentParser()
    q.add_argument("--window", action="store_true")
    if q.parse_args().window:
        return window()
    rows = []
    with sync_playwright() as p:
        for i in range(10):
            mode, level = i % 3, LEVELS[i % 5]
            rows.append({"第幾次": i + 1, "玩法": MODES[mode], "難度": level, **once(p.chromium, mode, level)})
            print(rows[-1], flush=True)
    wrong, slow = sum(bool(r["出錯"]) for r in rows), max(r["打開到能玩"] for r in rows)
    out = ROOT / "reports" / "開啟測試"
    with open(f"{out}.csv", "w", newline="", encoding="utf-8-sig") as h:
        w = csv.DictWriter(h, rows[0].keys())
        w.writeheader(), w.writerows(rows)
    md = ["# 標準 6：示範穩不穩（開啟測試）", "", f"{datetime.datetime.now():%Y-%m-%d %H:%M} 量的。每次都用全新的 Edge、切斷網路、打完一整場 2 分鐘的比賽。",
          f"\n**10 次裡出錯 {wrong} 次；最慢 {slow:.1f} 秒能開始玩（包括開始前倒數的約 2 秒）。**\n",
          "| " + " | ".join(rows[0]) + " |", "|" + "---|" * len(rows[0]), *("| " + " | ".join(str(v) or "沒有" for v in r.values()) + " |" for r in rows)]
    out.with_suffix(".md").write_text("\n".join(md) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
