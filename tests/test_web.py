"""網頁版（手機也能玩）和原版逐格比對：同樣的局面，規則、AI 看到的畫面、AI 的決定都要一樣。用電腦內建的 Edge 跑網頁程式。"""
import json
import sys
from contextlib import contextmanager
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


@contextmanager
def web_page(browser, w=1500, h=860, touch=False):
    """打開遊戲、等 AI 載入好；bad 收集網頁上的錯誤"""
    c = browser.new_context(viewport=dict(width=w, height=h), has_touch=touch, is_mobile=touch)
    q, bad = c.new_page(), []
    q.on("pageerror", lambda e: bad.append(str(e)))
    q.goto((ROOT / "play" / "index.html").as_uri())
    q.wait_for_function("ready && state == 'menu'")
    yield q, bad
    c.close()


def positions(mode, seed):
    """打到一半的各種局面：每個人反應、手、速度、看畫面的選項都不同，大家往球衝（多一點碰撞、進球和擠在一起）"""
    g = Game([mode] * W, "cpu", seed)
    r = torch.Generator().manual_seed(seed)
    g.dly.copy_(torch.randint(0, 37, (W, NP), generator=r)), g.nk.copy_(torch.rand(W, NP, generator=r) * .4), g.vm.copy_((.8 + .2 * torch.rand(W, NP, generator=r)) * VMAX)
    g.vw.copy_(torch.randint(0, 4, (W, NP), generator=r))
    g.reset(1.0)
    for i in range(30):
        to = g.bp[:, :1] - g.mp + .3 * torch.randn(W, NP, 2, generator=r)
        g.cmd.copy_(to / to.norm(dim=-1, keepdim=True).clamp(min=.1) * VMAX * torch.rand(W, NP, 1, generator=r) * (g.on == 1)[..., None])
        g.advance()
    return g


def rows(g):
    x = {n: g.x[n].tolist() for n in ("mode", "bp", "bv", "bon", "mp", "mv", "mn", "cmd", "on", "lost", "t", "age", "done", "rew", "goals", "touch", "side", "hold", "fouls", "dly", "nk", "vm", "vw")}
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
    """大師：網路輸出、選的動作、「贏的機會」都要一樣（網頁用半精度存，允許一點點誤差）"""
    k = web_export.load(web_export.JUDGE)
    pi, vf, vd = Policy(k["kind"], k["width"]), Net(BINS, k["width"]), ValueDist("cpu")
    pi.load_state_dict(k["pi"]), vf.load_state_dict(k["vf"])
    page.add_script_tag(path=str(ROOT / "play" / "ai_best.js"))
    page.evaluate("() => { window.PI = new Hockey.Net(AIS.best) }")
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
        q.wait_for_function("() => clip || state == 'over'")
        if q.evaluate("() => !!clip"):                                          # 最後一球的慢動作：按一下球桌就跳過
            q.touchscreen.tap(195, 420)
        q.wait_for_function("() => state == 'over'")
        assert q.inner_text("#title") and q.is_visible("#again")
        q.click("#home")
    assert not bad, bad
    c.close()


def test_every_level_has_its_file_and_its_own_body():
    said = json.loads((ROOT / "play" / "ai.js").read_text(encoding="utf-8").splitlines()[2].removeprefix("const LEVELS=").removesuffix(";"))
    assert said == [web_export.about(*q) for q in web_export.LEVELS]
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
    q.evaluate("async () => { window.nets = await load(match); window.again = () => { table(quick(true), nets); state = 'play' } }")
    back = q.evaluate("""() => { const real = requestAnimationFrame; window.requestAnimationFrame = () => 0;
      const pull = over => { again(); wait = 0; g.mp[0] = [0, -RM]; g.mv[0] = [0, 0]; target = [0, over]; for (let i = 0; i < 60; i++) { g.hold.fill(0); step(); wait = 0 }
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
    assert q.evaluate("() => { again(); wait = 5; g.mp[0] = [.1, -.5]; step(); return before.mp[0][0] == g.mp[0][0] }")
    q.set_viewport_size(dict(width=664, height=390))                             # 橫放：看不到球桌，要自動暫停
    q.wait_for_function("() => state == 'pause'")
    assert not bad, bad
    c.close()


WAITS = """([mode, score, quick]) => { const pi = new Hockey.Net(AIS.best), out = [];
  for (let i = 0; i < 80; i++) {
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
    assert q.evaluate("LEVELS.filter(l => l.hurry).map(l => l.id)") == ["best"]
    hurry = "([m, n]) => { const x = new Float32Array(n).fill(.1); x[SELF + 3 * ENT + 2] = -.5; return Array.from(Hockey.hurry(m, x)).flatMap((v, j) => Math.abs(v - .1) < 1e-6 ? [] : [j]) }".replace("SELF", str(view.SELF)).replace("ENT", str(view.ENT))
    ball = view.SELF + 3 * view.ENT
    changed = [set(q.evaluate(hurry, [m, DIM])) - {ball + 2} for m in range(3)]
    assert changed == [{12, 13, ball + 24} | {view.SELF + k * view.ENT + 8 for k in range(3)}, {ball + 24}, set()]
    for mode, score in ((0, [0, 0, 3, 0]), (1, [0, 0, 0, 0])):
        old, new = (q.evaluate(WAITS, [mode, score, z]) for z in (False, True))
        print(f"玩法 {mode}：拖 {old:.1f} 秒 → {new:.1f} 秒")
        assert new < 2.5 < old - 1, f"玩法 {mode}：原本 {old:.1f} 秒，現在 {new:.1f} 秒"


ROBOT = """() => { const send = (type, w) => { const r = cv.getBoundingClientRect(); $('#stage').dispatchEvent(new PointerEvent(type, { bubbles: true, clientX: r.left + cx + w[0] * U, clientY: r.top + cy - w[1] * U, pointerType: 'mouse', pointerId: 7 })) };
  let seen = null, at = 0; setInterval(() => { const n = performance.now(); if (state != 'exam') return; const { part, t } = Exam.now;
    if (part == 'react' && !t.done) { if (seen !== t) { seen = t; if (t.x == null) send('pointermove', [0, -.7]) } if (t.shown && !t.went && n - t.shown > 150) { t.went = 1; send('pointermove', [t.x + t.side * .06, -.7]) } }
    if (part == 'aim' && n > at) { const to = (t.n % 2 ? 1 : -1) * [.25, .45, .7][t.i] / 2; if (Math.abs(g.mp[0][0] - to) < .02) { send('pointerdown', [to, -.5]); at = n + 60 } else send('pointermove', [to, -.5]) } }, 8) }"""


def test_exam_lab_and_custom_work_from_start_to_end(browser):
    """測驗自己：機器人走完三關，量到的反應要對（它固定晚 0.15 秒動）；重現實驗會一場接一場；自訂比賽照選的身體打"""
    with web_page(browser) as (q, bad):
        q.evaluate("() => { Math.random = (r => () => state == 'exam' ? 0 : r())(Math.random); Object.assign(Exam.run, { reacts: 3, taps: 5, rivals: ['easy', 'sharp'], mins: .05 }) }")
        q.click(".more [data-page=exam]")
        q.click("#e-go")
        q.wait_for_function("state == 'card'")
        q.evaluate(ROBOT)
        for _ in range(2):                                                      # 第 1、2 關
            q.click("#again")
            q.wait_for_function("state == 'exam'")
            q.wait_for_function("state == 'card'", timeout=20000)
        for _ in range(2):                                                      # 第 3 關：打兩個 AI
            q.click("#again")
            q.wait_for_function("state == 'play'")
            q.wait_for_function("state == 'card'", timeout=20000)
        r = q.evaluate("Exam.result")
        assert len(r["react"]) == 3 and all(150 <= v < 230 for v in r["react"]), r["react"]
        assert len(r["aim"]) == 3 and all(a["bits"] > 5 and not a["miss"] for a in r["aim"]) and [p["id"] for p in r["play"]] == ["easy", "sharp"]
        q.click("#again")
        q.wait_for_function("state == 'menu' && !$('#e-old').hidden")
        text = q.evaluate("Exam.text()")
        (a, b), (c, d) = ((p["me"], p["ai"]) for p in r["play"])
        assert "反應：0." in text and f"對戰：新手 {a} 比 {b}、神準 {c} 比 {d}（你的球數寫在前面）" in text, text                          # 這個寫法不要改：貼進報告時是照它讀的
        # 和大師打成平手 -> 實力就是大師；每場都大勝 -> 比最強的還強
        same, top = q.evaluate("""() => { const ids = LEVELS.map(l => l.id), at = s => { Exam.result = { ...Exam.result, play: ids.map(id => { const p = 1 / (1 + Math.exp(STRENGTH[id] - s)); return { id, me: Math.round(200 * p), ai: Math.round(200 * (1 - p)) } }) }; return Exam.rank().s }; return [at(0), at(3)] }""")
        assert abs(same) < .05 and 2.5 < top < 3.2, (same, top)

        q.click("#p-exam .back")
        q.click(".more [data-page=lab]")
        assert q.evaluate("Math.max(...[...document.querySelectorAll('.test .vs')].map(p => p.offsetHeight))") < 70      # 「大師 對 普通」要排成一行（最多兩行），不能一個字一行
        q.click("#l-list .test:nth-child(2) .foot .small")
        q.wait_for_function("state == 'play'")
        assert q.evaluate("[g.dly.slice(0, 2), g.nk.slice(0, 2).map(v => +v.toFixed(2)), seats.map(s => s.ai)]") == [[16, 6], [.28, .28], ["best", "mid"]]
        q.evaluate("() => { g.lost[2] = 6; g.lost[0] = 3; g.t = TIME_LIMIT_S * FPS - 5; wait = 0 }")
        q.wait_for_function("$('#l-text').textContent.includes('第 2 場') && $('#l-text').textContent.includes('大師，反應 0.27 秒　6 球') && $('#l-text').textContent.includes('0.10 秒　3 球')")
        q.click("#pause")
        q.click("#home")
        q.wait_for_function("state == 'menu' && $('#strip').hidden")

        q.click("#p-lab .back")
        q.click(".more [data-page=custom]")
        q.click("#c-modes button[data-v='1']")
        q.click("#c-seats .seat:nth-child(4) summary")
        q.click("#c-seats .seat:nth-child(4) .seg button[data-v=sharp]")
        q.evaluate("() => { const i = document.querySelectorAll('#c-seats .seat:nth-child(4) input')[0]; i.value = 30; i.oninput() }")
        assert "沒遇過這樣的設定（反應）" in q.evaluate("$('#c-seats .seat:nth-child(4) .alarm').textContent")
        odd, normal = q.evaluate("() => { const say = v => { set.react = v; show(); return $('#rnote').textContent }, old = set.level; set.level = 'sharp'; const out = [say(6), say(null)]; set.level = old; show(); return out }")
        assert "沒練過" in odd and "原本的設定" in normal, (odd, normal)                                    # 神準只練過固定的身體，比賽中拉滑桿也要提醒
        q.click("#c-go")
        q.wait_for_function("state == 'play'")
        assert q.evaluate("[seats.map(s => s.ai || 'me'), g.dly[3], g.nk[3], seats[3].every]") == [["me", "mid", "mid", "sharp"], 30, 0, 2]
    assert not bad, bad


def test_buttons_fit_on_small_phones(browser):
    """小手機上，選單的每個按鈕都要看得到全部，不會超出螢幕"""
    for w, h in ((360, 640), (390, 664), (320, 568)):
        with web_page(browser, w, h, True) as (q, bad):
            for name in ("home", "custom", "lab", "exam"):
                q.evaluate("n => page(n)", name)
                wide = q.evaluate("n => [...document.querySelectorAll('#p-' + n + ' button, #p-' + n + ' .seg')].filter(b => b.offsetParent && (b.getBoundingClientRect().right > innerWidth - 4 || b.getBoundingClientRect().left < 4)).map(b => b.textContent)", name)
                assert not wide, (w, name, wide)
        assert not bad, bad


def finger(c, q):
    """用一根手指按、拖、放開"""
    f = c.new_cdp_session(q)
    return lambda kind, x=0, y=0: f.send("Input.dispatchTouchEvent", dict(type="touch" + kind, touchPoints=[] if kind == "End" else [dict(x=x, y=y)]))


HOLD = "for (let i = 0; i < 60; i++) { g.bp[0] = [0, -.5]; g.bv[0] = [0, 0]; g.hold.fill(0); wait = 0; step() }"      # 球停在自己這邊打 1 秒


def test_things_a_first_time_player_ran_into(browser):
    """12/27 找人扮演第一次玩的人，找到的毛病：每一條都重現一次，之後不會再壞"""
    with web_page(browser, 1366, 620) as (q, bad):                              # 小筆電
        low = q.evaluate("() => [$('#menu').scrollHeight - $('#menu').clientHeight, $('#p-home a.text').getBoundingClientRect().bottom]")
        assert low[0] <= 0 and low[1] <= 620, low                              # 首頁不用捲就看得到最下面
        q.evaluate("page('lab')"), q.click("#l-list .test:nth-child(1) .foot .small")
        q.wait_for_function("state == 'play' && !$('#strip').hidden")
        q.click("#p-lab .back"), q.click("#go")
        q.wait_for_function("state == 'play' && match.kind == 'quick'")
        assert q.evaluate("$('#strip').hidden && match.speed == 1")             # 實驗的字和快轉不會留在自己的比賽
        q.click("#levels button[data-v=easy]")
        assert "重新開始" in q.inner_text("#go")                                 # 比賽中換難度：寫清楚要按哪裡
        # 進一球，再打到時間到：結尾沒有進球就不播重播；結果卡片的重播是真正最後進的那一球
        q.evaluate("() => { set.replay = 'last'; wait = 0; tick = 1; %s g.bp[0] = [0, .85]; g.bv[0] = [0, 4]; g.mp[1] = [.4, .3]; g.hist.fill(g.snap()) }" % HOLD)
        q.wait_for_function("stats.tape")
        q.evaluate("() => { %s%s%s g.t = TIME_LIMIT_S * FPS - 3 }" % (HOLD, HOLD, HOLD))
        q.wait_for_function("$('#call').textContent == '時間到'")
        assert q.evaluate("!clip")
        q.wait_for_function("state == 'over'")
        q.click("#rerun")
        q.wait_for_function("clip")
        assert q.evaluate("Math.abs(clip.f[clip.f.length - 8].bp[clip.b][1])") > .85
        q.keyboard.press("r")                                                   # 重播到一半重新開始：重播的字收掉，而且用新選的難度
        q.wait_for_function("state == 'play' && !clip && $('#tape').hidden && seats[1].ai == 'easy'")
        q.evaluate("() => { const i = $('#react'); i.value = 6; i.oninput({ target: i }) }")
        assert "改成 0.10 秒" in q.inner_text("#lnote")                          # 改過的反應要寫出來，回選單就還原
        q.keyboard.press("Escape"), q.click("#home")
        q.wait_for_function("state == 'menu' && set.react == null && seats[0].dly == level('easy').dly")
        q.evaluate("page('custom')")
        mine = q.evaluate("localStorage.getItem('hockey.custom')")
        q.evaluate("page('lab')"), q.click("#l-list .test:nth-child(6) .foot .text")                                 # 「隊友會溝通」按「自己調」：看得出誰會溝通，也不會蓋掉自己的設定
        assert [("會溝通" in t) for t in q.locator("#c-seats .seat summary").all_inner_texts()] == [True, True, False, False]
        assert q.evaluate("localStorage.getItem('hockey.custom')") == mine
        q.evaluate("page('home')"), q.evaluate("page('custom')")
        assert q.evaluate("$('#c-seats summary span').textContent") == "你"
        q.click("#c-go")
        q.wait_for_function("state == 'play'")
        for want in ("state == 'pause'", "state == 'menu' && $('#menu').dataset.page == 'custom'", "$('#menu').dataset.page == 'home'"):      # 上一頁：暫停 → 選單 → 首頁
            q.go_back(), q.wait_for_function(want), q.wait_for_timeout(100)
        assert not bad, bad
    with web_page(browser, 360, 640, True) as (q, bad):                         # 小手機：測驗自己
        touch = finger(q.context, q)
        q.evaluate("page('exam')"), q.tap("#e-go")
        q.wait_for_function("state == 'card'")
        q.tap("#again")
        q.wait_for_function("state == 'exam'")
        touch("Start", 180, 500), q.wait_for_function("performance.now() > Exam.now.t.free + 50"), touch("Move", 230, 500)
        q.wait_for_function("$('#call').textContent.startsWith('太早動了')")
        touch("Move", 180, 500), q.wait_for_function("Exam.now.t.shown")        # 提示停著的時候把手指移回來，不再算一次太早動
        q.wait_for_timeout(150), touch("Move", 180 + 20 * q.evaluate("Exam.now.t.side"), 500)
        q.wait_for_function("Exam.result.react.length == 1 && $('#call').textContent.endsWith('秒')")
        assert q.evaluate("Exam.result.early") == 1
        q.set_viewport_size(dict(width=640, height=360))                        # 轉橫真的會停；離開要按兩次
        q.wait_for_function("state == 'card' && $('#title').textContent == '暫停'")
        q.set_viewport_size(dict(width=360, height=640))
        q.tap("#home")
        assert q.evaluate("state") == "card" and "真的要離開" in q.inner_text("#home")
        q.tap("#home"), q.wait_for_function("state == 'menu'"), q.evaluate("page('home')")
        for _ in range(2):                                                      # 上一場把卡片往下滑過，下一場打完還是從最上面看
            q.tap("#go"), q.wait_for_function("state == 'play'")
            q.evaluate("() => { wait = 0; tick = 1; g.t = TIME_LIMIT_S * FPS - 3 }")
            q.wait_for_function("state == 'over'")
            assert q.evaluate("$('#cover').scrollTop") == 0
            q.evaluate("() => { $('#cover').scrollTop = 400; $('#home').click() }"), q.wait_for_function("state == 'menu'")
        assert not bad, bad
