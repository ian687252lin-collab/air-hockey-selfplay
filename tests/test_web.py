"""網頁版（手機也能玩）和原版逐格比對：同樣的局面，規則、AI 看到的畫面、AI 的決定都要一樣。用電腦內建的 Edge 跑網頁程式。"""
import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import game, net, view, web_export  # noqa: E402
from src.base import ROOT  # noqa: E402
from src.chance import chance, ffa_chance  # noqa: E402
from src.game import FPS, HIST, NP, TIME_LIMIT_S, VMAX, Game  # noqa: E402
from src.net import BINS, Net, Policy, ValueDist  # noqa: E402
from src.view import DIM, look  # noqa: E402

W = 48
HISTORY = ("bp", "bv", "bon", "hold", "mp", "mv", "cmd", "on", "lost")
LOAD = """rows => { window.G = rows.map(r => { const g = new Hockey.Game(r.mode); Object.assign(g, r); return g });
  return G.map(g => [0, 1].map(p => [0, 1, 2, 3].map(k => Array.from(g.look(k, !!p))))) }"""
STEP = """() => G.map(g => { g.nk = [0, 0, 0, 0]; g.advance(4);
  return Object.fromEntries(['bp', 'bv', 'bon', 'mp', 'mv', 'on', 'lost', 'goals', 'side', 'hold', 't', 'done', 'fouls', 'rew'].map(n => [n, g[n]])) })"""


@pytest.fixture(scope="module")
def browser():
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        b = p.chromium.launch(channel="msedge")
        yield b
        b.close()


@pytest.fixture(scope="module")
def page(browser):
    q = browser.new_page()
    for f in ("ai.js", "engine.js"):
        q.add_script_tag(path=str(ROOT / "play" / f))
    return q


def positions(mode, seed):
    """打到一半的各種局面：每個人反應、手、速度都不同，大家往球衝（多一點碰撞、進球和擠在一起）"""
    g = Game([mode] * W, "cpu", seed)
    r = torch.Generator().manual_seed(seed)
    g.dly.copy_(torch.randint(0, 37, (W, NP), generator=r)), g.nk.copy_(torch.rand(W, NP, generator=r) * .4), g.vm.copy_((.8 + .2 * torch.rand(W, NP, generator=r)) * VMAX)
    g.reset(1.0)
    for i in range(30):
        to = g.bp[:, :1] - g.mp + .3 * torch.randn(W, NP, 2, generator=r)
        g.cmd.copy_(to / to.norm(dim=-1, keepdim=True).clamp(min=.1) * VMAX * torch.rand(W, NP, 1, generator=r) * (g.on == 1)[..., None])
        g.advance()
    return g


def rows(g):
    x = {n: g.x[n].tolist() for n in ("mode", "bp", "bv", "bon", "mp", "mv", "mn", "cmd", "on", "lost", "t", "age", "done", "rew", "goals", "touch", "side", "hold", "fouls", "dly", "nk", "vm")}
    h = {n: g.x["h" + n].tolist() for n in HISTORY}
    return [{**{n: v[w] for n, v in x.items()}, "fi": g.fi, "hist": [{n: h[n][f][w] for n in HISTORY} for f in range(HIST)]} for w in range(W)]


@pytest.mark.parametrize("mode", [0, 1, 2])
def test_same_view_and_same_physics(page, mode):
    g = positions(mode, 11 + mode)
    seen = torch.tensor(page.evaluate(LOAD, rows(g)))                              # [桌, 2, 4, DIM]
    mine = torch.stack([look(g, torch.zeros(W, NP, DIM), p) for p in (False, True)], 1).clone()
    bad = (seen - mine).abs().amax(-1) > 2e-3
    assert bad.float().mean() < .01, f"看到的畫面有 {bad.float().mean():.1%} 不一樣，在第 {((seen - mine).abs() > 2e-3).nonzero()[:8].tolist()} 格"
    before = {n: g.x[n].clone() for n in ("fouls", "lost")}
    g.nk.fill_(0), g.advance(4)
    out = page.evaluate(STEP)
    new = (g.fouls != before["fouls"]) | (g.lost != before["lost"]).any(1)         # 這 4 格裡有重新開球：球放哪裡是隨機的，不比
    assert new.sum() < W / 2
    for n in out[0]:
        a, b = torch.tensor([q[n] for q in out], dtype=torch.float), g.x[n].float()
        d = (a - b).abs().flatten(1).amax(1) if a.dim() > 1 else (a - b).abs()
        if n in ("bp", "bv", "side", "hold", "bon"):
            d = d[~new]
        assert (d > 2e-3).float().mean() <= .03, f"{n} 不一樣：{d.topk(3)}"


def test_same_network_and_same_winning_chance(page):
    """三個難度裡最強的那個：網路輸出、選的動作、「贏的機會」都要一樣（網頁用半精度存，允許一點點誤差）"""
    k = web_export.load(web_export.LEVELS[-1][3])
    pi, vf, vd = Policy(k["kind"], k["width"]), Net(BINS, k["width"]), ValueDist("cpu")
    pi.load_state_dict(k["pi"]), vf.load_state_dict(k["vf"])
    page.add_script_tag(path=str(ROOT / "play" / f"ai_{web_export.LEVELS[-1][0]}.js"))
    page.evaluate("id => { window.PI = new Hockey.Net(AIS[id]) }", web_export.LEVELS[-1][0])
    for mode in range(3):
        g = positions(mode, 5)
        x, now = look(g, torch.zeros(W, NP, DIM)).clone(), look(g, torch.zeros(W, NP, DIM), True).clone()
        x = x[g.on == 1][::3]
        with torch.no_grad():
            o, v = pi.net(x), vd.mean(vf(now))
        a = torch.tensor(page.evaluate("x => x.map(r => Array.from(PI.out(new Float32Array(r))))", x.tolist()))
        assert (a - o).abs().max() < .1 and (a.argmax(-1) == o.argmax(-1)).float().mean() > .97
        said = page.evaluate("rows => rows.map(r => { const g = new Hockey.Game(r.mode); Object.assign(g, r); return Hockey.chance(g) })", rows(g))
        cal = k["chance"][mode]
        want = ffa_chance(v, g.lost, g.on, cal)[:, 0].tolist() if mode == 2 else [
            chance(v[w, 0].item(), cal, int(g.lost[w, 2]), int(g.lost[w, 0]), TIME_LIMIT_S - g.t[w].item() / FPS) for w in range(W)]
        assert max(abs(p - q) for p, q in zip(said, want)) < .02                  # 原版先四捨五入再算，差一點點正常


def test_numbers_come_from_the_rules():
    """ai.js 裡的規則數字要和現在的規則一樣（改了規則要重新匯出）"""
    line = (ROOT / "play" / "ai.js").read_text(encoding="utf-8").splitlines()[1]
    r = json.loads(line.removeprefix("const RULES=").removesuffix(";"))
    for n in web_export.RULES:
        assert r[n] == getattr(game, n), n
    for n in web_export.VIEW:
        assert r[n] == getattr(view, n), n
    assert r["PATH"] == list(view.PATH_FRAMES) and r["DIRS"] == net.DIRS and tuple(r["SPEEDS"]) == net.SPEEDS


def test_phone_can_play_a_whole_game(browser):
    """手機大小打開網頁：選玩法、開始、用手指拖得動擊球器、打完有結果，整路沒有錯誤，也沒有連到外面"""
    c = browser.new_context(viewport=dict(width=390, height=844), has_touch=True, is_mobile=True)
    q, bad = c.new_page(), []
    q.on("pageerror", lambda e: bad.append(str(e)))
    q.on("request", lambda r: r.url.startswith("http") and bad.append(r.url))
    q.goto((ROOT / "play" / "index.html").as_uri())
    finger = c.new_cdp_session(q)
    for mode in range(3):
        q.click(f"#modes button[data-v='{mode}']"), q.click("#go")
        q.wait_for_function("() => state == 'play'")
        q.evaluate("() => { wait = 0; tick = 1 }")
        finger.send("Input.dispatchTouchEvent", dict(type="touchStart", touchPoints=[dict(x=195, y=650)]))
        finger.send("Input.dispatchTouchEvent", dict(type="touchMove", touchPoints=[dict(x=230, y=620)]))
        q.wait_for_function("() => wait > 0 || Math.hypot(g.mp[0][0] - target[0], g.mp[0][1] - target[1]) < .02 || g.t - stats.from > 400")
        assert q.evaluate("() => g.t - stats.from") <= 400, "手指拖不動擊球器"
        finger.send("Input.dispatchTouchEvent", dict(type="touchEnd", touchPoints=[]))
        for _ in range(2):                                                      # 暫停兩次，開關都要在、按得動
            q.click("#pause")
            old = q.evaluate("() => set.ghost")
            q.click(".switch:has(#ghost)")
            assert q.evaluate("() => set.ghost") != old
            q.click("#again")
            q.wait_for_function("() => state == 'play'")
        q.evaluate("() => { g.t = TIME_LIMIT_S * FPS - 5; wait = 0 }")
        q.wait_for_function("() => state == 'over'")
        assert q.inner_text("#title") and q.is_visible("#again")
        q.click("#home")
    assert not bad, bad
    c.close()


def test_every_level_has_its_file():
    for i, *_ in web_export.LEVELS:
        assert (ROOT / "play" / f"ai_{i}.js").read_text(encoding="utf-8").splitlines()[1].startswith(f"AIS.{i}=")


def test_opens_without_network(browser):
    """標準 6 的量測程式本身：開一次、玩 3 秒，15 秒內能玩、沒有錯誤、沒有連網路"""
    from src.open_test import once
    r = once(browser.browser_type, 1, "easy", full=False)
    assert not r["出錯"] and 0 < r["打開到選單"] < r["打開到能玩"] < 15, r


def test_awkward_players(browser):
    """真人會做的怪動作：手指超過中線再拉回、兩根手指、手機橫放、進球後的停頓、只剩自己出局"""
    c = browser.new_context(viewport=dict(width=390, height=664), has_touch=True, is_mobile=True)
    q, bad = c.new_page(), []
    q.on("pageerror", lambda e: bad.append(str(e)))
    q.goto((ROOT / "play" / "index.html").as_uri())
    q.click("#go")
    q.wait_for_function("() => state == 'play' && wait == 0")
    # 命令一直指到中線另一邊，再往回拉：退 10 公分要和從停著開始一樣快（5 格左右，以前要 11 格）
    back = q.evaluate("""() => { const real = requestAnimationFrame; window.requestAnimationFrame = () => 0;
      const pull = over => { table(true); wait = 0; g.mp[0] = [0, -RM]; g.mv[0] = [0, 0]; target = [0, over]; for (let i = 0; i < 60; i++) { g.hold.fill(0); step(); wait = 0 }
        const y = g.mp[0][1]; target = [0, y - .5]; let n = 0; while (g.mp[0][1] > y - .1 && n < 40) { step(); wait = 0; n++ } return n };
      const r = [pull(-RM), pull(.3)]; window.requestAnimationFrame = real; real(loop); return r }""")
    assert back[1] <= back[0] + 2, back
    # 兩根手指：只跟後按的那一根
    q.evaluate("() => { state = 'play'; human = true }")
    f = c.new_cdp_session(q)
    f.send("Input.dispatchTouchEvent", dict(type="touchStart", touchPoints=[dict(x=100, y=500, id=1)]))
    f.send("Input.dispatchTouchEvent", dict(type="touchStart", touchPoints=[dict(x=100, y=500, id=1), dict(x=300, y=500, id=2)]))
    f.send("Input.dispatchTouchEvent", dict(type="touchMove", touchPoints=[dict(x=104, y=505, id=1), dict(x=300, y=500, id=2)]))
    assert q.evaluate("() => target[0]") > 0
    f.send("Input.dispatchTouchEvent", dict(type="touchEnd", touchPoints=[]))
    # 停頓時上一格和這一格要一樣，畫面才不會抖
    assert q.evaluate("() => { table(true); wait = 5; g.mp[0] = [.1, -.5]; step(); return before.mp[0][0] == g.mp[0][0] }")
    q.set_viewport_size(dict(width=664, height=390))                             # 橫放：看不到球桌，要自動暫停
    q.wait_for_function("() => state == 'pause'")
    assert not bad, bad
    c.close()


WAITS = """([mode, score, quick]) => { const pi = new Hockey.Net(AIS.best), out = [];
  for (let i = 0; i < 24; i++) {
    const g = new Hockey.Game(mode); g.lost = score.slice(); g.t = 7200; g.serve(0, 2); g.hist.fill(g.snap());
    while (Math.hypot(...g.bv[0]) < .3 && g.hold[0] < 415) {
      const c = [0, 1, 2, 3].map(k => { if (mode == 0 && k > 1) return [0, 0];
        const v = g.look(k); return Hockey.toWorld(Hockey.act(pi, quick ? Hockey.hurry(mode, v) : v, 0), mode == 0 ? 2 * k : k < 2 ? 0 : 2) });
      g.cmd = c; g.advance(4);
    }
    out.push(g.hold[0] / 60);
  }
  return out.reduce((a, b) => a + b) / out.length }"""


def test_master_does_not_stall(browser):
    """大師輪到開球：1 對 1 落後 3 分、2 對 2 平手，原本都把球放著很久，現在很快打出去（12/27 使用者說它怪怪的）"""
    q = browser.new_page()
    for f in ("ai.js", "ai_best.js", "engine.js"):
        q.add_script_tag(path=str(ROOT / "play" / f))
    assert q.evaluate("LEVELS.filter(l => l.calm).map(l => l.id)") == ["best"]
    hurry = "([m, n]) => { const x = new Float32Array(n).fill(.1); x[SELF + 3 * ENT + 2] = -.5; return Array.from(Hockey.hurry(m, x)).flatMap((v, j) => Math.abs(v - .1) < 1e-6 ? [] : [j]) }".replace("SELF", str(view.SELF)).replace("ENT", str(view.ENT))
    ball = view.SELF + 3 * view.ENT
    changed = [set(q.evaluate(hurry, [m, DIM])) - {ball + 2} for m in range(3)]
    assert changed == [{12, 13} | {view.SELF + k * view.ENT + 8 for k in range(3)}, {ball + 24}, set()]
    for mode, score in ((0, [0, 0, 3, 0]), (1, [0, 0, 0, 0])):
        old, new = (q.evaluate(WAITS, [mode, score, z]) for z in (False, True))
        print(f"玩法 {mode}：拖 {old:.1f} 秒 → {new:.1f} 秒")
        assert new < 2.5 < old - 1, f"玩法 {mode}：原本 {old:.1f} 秒，現在 {new:.1f} 秒"
