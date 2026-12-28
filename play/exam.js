// 測驗自己：反應、瞄準、和五個 AI 各打一場。結果只留在自己的裝置，最後給一串文字可以複製。
'use strict';
const Exam = (() => {
  const run = { reacts: 12, taps: 14, rivals: LEVELS.map(l => l.id), goals: 3, mins: 1.5 };                                  // 做幾次、打誰（自動測試時會改少）
  const DISTS = [.25, .45, .7], SKIP = 2, R0 = .045, REST = 900, BACK = 500;           // 兩個圈的距離、前幾下不算、圈的大小、結果停多久再下一球、之後多久內還可以把手移回來
  const mid = a => { const s = [...a].sort((p, q) => p - q), n = s.length; return n % 2 ? s[n >> 1] : (s[n / 2 - 1] + s[n / 2]) / 2 }, mean = a => a.reduce((p, q) => p + q, 0) / a.length;
  const board1 = () => ({ mode: 0, win: run.goals, lives: LIVES, mins: run.mins, speed: 1, kind: 'exam', seats: [{ me: true }, bodyOf('easy')] });
  const at = p => { part = p; $('#menu').inert = !!p };        // 測到一半時，旁邊的選單先鎖起來，才不會按到就全部重來
  let part = '', r, t = null, todo = null;                     // r：這次的結果；t：正在做的那一題；todo：按下卡片上的按鈕要做什麼

  // ---- 卡片：說明和中間的結果 ----
  function card(title, text, button, then, rows = []) { $('#title').textContent = title; $('#sub').textContent = text; facts(rows, false); $('#curve').hidden = $('#rerun').hidden = true; $('#again').textContent = button; todo = then; say(''); go('card') }
  function begin() {
    at(''); t = null; r = { when: new Date().toLocaleString('zh-TW', { hour12: false }), device: TOUCH ? '手機或平板（手指）' : '電腦（滑鼠）', react: [], wrong: 0, early: 0, aim: [], play: [] }; start(board1()).then(() => {
      card('第 1 關：反應', `球會停在中間，等一下突然往左或往右射過來。${TOUCH ? '手指先按住球桌不動' : '滑鼠先停著不動'}，一看到球動就往球去的那一邊動。一共 ${run.reacts} 次。`, '開始', () => { at('react'); go('exam'); fresh() });
    });
  }
  const next = () => todo?.();

  // ---- 第 1 關：反應 ----
  const later = free => free + 600 + Math.random() * 1800;     // 手停好以後，隔一段猜不到的時間球才動
  function fresh(text = '等球動', sub = '') {                    // text：上一球的結果，停 0.9 秒看得清楚；這段時間手可以自由移回來，不算太早動
    const free = performance.now() + REST; t = { free, at: later(free), side: Math.random() < .5 ? -1 : 1, from: null, p: [0, .25], v: [0, 0], shown: 0, x: t?.x, base: t?.x }; say(text, sub, REST); target = null;
  }
  function reactFrame(now, dt) {
    if (now >= t.at && !t.shown) { t.v = [t.side * .55, -2.2]; t.shown = now; t.from = t.x }                        // 這一格畫面上球第一次動
    if (t.shown) { t.p = [t.p[0] + t.v[0] * dt, t.p[1] + t.v[1] * dt]; if (now - t.shown > 1300) fresh('太慢了', '再一次') }
    scene([[t.x ?? 0, -.75]], t.p); note(`反應　${r.react.length} / ${run.reacts}`, r.react.length / run.reacts);
  }
  function reactPoint(e, down) {
    if (TOUCH && !fingers.length) return; const q = place(e)[0], now = performance.now(); if (t.x == null || down) { t.x = t.base = q; return } t.x = q;
    if (!t.shown) {
      if (Math.abs(q - t.base) <= (now < t.free ? .02 : .05)) return;
      if (now < t.free + BACK) { t.base = q; t.free = Math.max(t.free, now + 300); t.at = later(t.free); return }                 // 還在把手移回來：等停好再重新算，不算太早動
      r.early++; return fresh('太早動了', '球還沒動，先停著');
    }
    const d = q - (t.from ?? t.base); if (Math.abs(d) < .012) return; const ms = e.timeStamp - t.shown;
    if (Math.sign(d) != t.side) { r.wrong++; return fresh('方向反了', '再一次') } if (ms < 90) { r.early++; return fresh('太早動了', '這麼快一定是用猜的，不算') }
    r.react.push(Math.round(ms)); const text = `${(ms / 1000).toFixed(3)} 秒`; if (r.react.length < run.reacts) return fresh(text); say(text, '', REST); setTimeout(aimIntro, REST, t = { ...t, done: 1 });
  }

  // ---- 第 2 關：瞄準（算法同 src/aim_test.py：來回點兩個圈，看多快、多散）----
  function aimIntro() {
    card('第 2 關：瞄準', `兩個圈輪流亮，${TOUCH ? '用手指點亮的那一個' : '把藍色擊球器移到亮的那一個上面按一下滑鼠'}。越快越好，但要點在圈裡：又快又準，分數就高。三種距離，各 ${run.taps} 下。`, '開始', () => { at('aim'); t = { i: 0, n: 0, hits: [], last: 0 }; go('exam'); target = [0, -.75]; g.mp[0] = [0, -.75]; g.mv[0] = [0, 0] }, [['你的反應', `${(mid(r.react) / 1000).toFixed(3)} 秒`], ['大師的反應', '0.267 秒']]);
  }
  const spot = side => [side * DISTS[t.i] / 2, -.5];
  function aimFrame(now, dt) {
    t.acc = (t.acc || 0) + dt * FPS; while (t.acc >= 1) { t.acc--; follow(); g.bon.fill(0); g.hold.fill(0); before = snap(); g.t = Math.min(g.t, 24000); g.advance(1) }
    const lit = t.n % 2 ? 1 : -1; scene(TOUCH ? [] : [g.mp[0]], null, () => { for (const s of [-1, 1]) { disc(spot(s), R0, s == lit ? '#ff8a3d' : '#c9d5e4', s == lit ? .95 : .8); circle(spot(s), R0, s == lit ? '#c4571a' : '#9fb1c8', .006) } }); note(`瞄準　第 ${t.i + 1} 種距離，${t.n} / ${run.taps}`, (t.i + t.n / run.taps) / DISTS.length);
  }
  function aimPoint(e, down) {
    if (!TOUCH) target = place(e); if (!down || e.target.closest?.('button')) return; const p = TOUCH ? place(e) : g.mp[0], now = e.timeStamp;
    t.hits.push({ x: p[0], side: t.n % 2, dt: t.n ? now - t.last : 0, ok: Math.hypot(p[0] - spot(t.n % 2 ? 1 : -1)[0], p[1] + .5) < R0 + RM * .5 }); t.last = now; t.n++; beep(t.hits[t.hits.length - 1].ok ? 700 : 240, .05, .15);
    if (t.n < run.taps) return; const h = t.hits.slice(SKIP), two = [0, 1].map(s => h.filter(q => q.side == s).map(q => q.x)), m = two.map(mean), sd = Math.sqrt(mean(two.map((a, i) => mean(a.map(x => (x - m[i]) ** 2))))), amp = Math.abs(m[1] - m[0]), time = mean(h.map(q => q.dt)) / 1000;
    r.aim.push({ dist: DISTS[t.i], bits: Math.log2(amp / Math.max(4.133 * sd, 1e-4) + 1) / time, time, miss: h.filter(q => !q.ok).length, cm: sd * 100 });
    if (++t.i < DISTS.length) { t.n = 0; t.hits = [] } else playIntro();
  }
  const bits = () => mean(r.aim.map(a => a.bits));

  // ---- 第 3 關：和五個 AI 各打一場 ----
  function playIntro() { card('第 3 關：對戰', `和 ${run.rivals.length} 個 AI 各打一場，先進 ${run.goals} 球或打滿 ${Math.round(run.mins * 60)} 秒。`, `先打${level(run.rivals[0]).name}`, rival, [['你的瞄準分數', bits().toFixed(1)], ['大師的瞄準分數', '平均 3.3，最好 3.8']]) }
  function rival() { at('play'); const id = run.rivals[r.play.length]; start({ ...board1(), seats: [{ me: true }, bodyOf(id)] }) }
  const scores = () => r.play.map(p => [`打${level(p.id).name}`, `你 ${p.me} 比 ${p.ai}`]);
  function done() {
    r.play.push({ id: run.rivals[r.play.length], me: g.lost[2], ai: g.lost[0] }); const n = r.play.length, rows = scores();
    if (n < run.rivals.length) card(g.lost[2] > g.lost[0] ? '你贏了！' : g.lost[2] < g.lost[0] ? 'AI 贏了' : '平手', `你 ${g.lost[2]} 比 ${g.lost[0]} ${level(r.play[n - 1].id).name}`, `接著打${level(run.rivals[n]).name}`, rival, rows); else finish();
  }
  function rank() {                                            // 實力：讓「進球的機會」最符合五場比數的那個位置（大師 = 0，越大越強）
    let s = -1; const all = r.play.filter(p => STRENGTH[p.id] != null); if (!all.length) return null;
    for (let i = 0; i < 60; i++) { let d = -(s + 1) / 4, h = -1 / 4; for (const p of all) { const q = 1 / (1 + Math.exp(STRENGTH[p.id] - s)), n = p.me + p.ai; d += p.me - n * q; h -= n * q * (1 - q) } s -= clamp(d / h, -1, 1) }
    const like = all.map(p => [Math.abs(STRENGTH[p.id] - s), p.id]).sort((a, b) => a[0] - b[0])[0][1], by = all.map(p => STRENGTH[p.id]), v = STRENGTH[like], near = 10 / (1 + Math.exp(v - s)), name = `「${level(like).name}」`;
    const says = near < 3.5 && v == Math.min(...by) ? `比${name}還弱一些` : near > 6.5 && v == Math.max(...by) ? `比${name}還強` : `和${name}差不多`;      // 和最弱的打也輸很多、和最強的打也贏很多時，不要說差不多（src/human.py 照這幾種寫法讀）
    return { s, like, says, share: 10 / (1 + Math.exp(STRENGTH.best - s)) };
  }
  function lines() {
    const k = rank(); return [['日期', r.when], ['用什麼玩', r.device], ['反應', `${(mid(r.react) / 1000).toFixed(3)} 秒（${r.react.length} 次的中間值，最快 ${(Math.min(...r.react) / 1000).toFixed(3)}、最慢 ${(Math.max(...r.react) / 1000).toFixed(3)}；方向反了 ${r.wrong} 次、太早動 ${r.early} 次）`],
      ['瞄準', `${bits().toFixed(2)} 分，又快又準分數就高（近、中、遠的圈：${r.aim.map(a => a.bits.toFixed(2)).join('、')}；每一下平均 ${mean(r.aim.map(a => a.time)).toFixed(2)} 秒，落點散開 ${r.aim.map(a => a.cm.toFixed(1)).join('、')} 公分）`],
      ['對戰', r.play.map(p => `${level(p.id).name} ${p.me} 比 ${p.ai}`).join('、') + '（你的球數寫在前面）'], ...(k ? [['實力', `大約${k.says}；和大師打，估計每 10 球進 ${k.share.toFixed(1)} 球`]] : [])];
  }
  const text = () => '桌上曲棍球 AI：真人測驗\n' + lines().map(([a, b]) => `${a}：${b}`).join('\n') + '\n（大師：反應 0.267 秒，瞄準平均 3.3 分、最好 3.8 分）';
  function finish() { keep('exam', r); at(''); const k = rank(); card('測驗完成', k ? `你的實力大約${k.says}。` : '', '看完整結果', () => { demo(); page('exam') }, [['反應', `${(mid(r.react) / 1000).toFixed(3)} 秒`], ['瞄準分數', bits().toFixed(1)], ...scores()]) }

  // ---- 畫面 ----
  const note = (s, part) => { if ($('#odds span').textContent != s) { $('#odds span').textContent = s; oddsText = clockText = ''; $('#odds i').style.width = part * 100 + '%' } };
  function pause() { if (part == 'react' && t.done) return; card('暫停', part == 'aim' ? '這一種距離會從頭來。' : '', '繼續', () => { go('exam'); if (part == 'react') fresh(); else { t.n = 0; t.hits = [] } }) }
  function scene(hands, ball, extra) {
    const w = cv.width / dpr, h = cv.height / dpr; drawBack(); x.setTransform(1, 0, 0, 1, 0, 0); x.clearRect(0, 0, cv.width, cv.height); x.setTransform(dpr, 0, 0, dpr, 0, 0); x.drawImage(back, 0, 0, w, h); lights(performance.now());
    extra?.(); if (ball) puck(ball); for (const p of hands) mallet(p, 0); if (callEnd && performance.now() > callEnd) say('');
  }
  function frame(now, dt) { if (part == 'react' && !t.done) reactFrame(now, dt); else if (part == 'aim') aimFrame(now, dt) }
  function point(e, down) { if (e.target.closest?.('#pause')) return; if (part == 'react' && !t.done) reactPoint(e, down); else if (part == 'aim') aimPoint(e, down) }
  function show() {                                            // 選單裡的那一頁：說明、上次的結果
    const old = saved('exam', null, v => v.react.length && v.aim.length && v.play.every(p => LEVELS.some(l => l.id == p.id))); if (old) r = old; $('#e-old').hidden = !old; if (old) $('#e-rows').replaceChildren(...lines().map(([a, b]) => { const p = el('p'); p.append(el('b', a), el('span', b)); return p }));
  }
  $('#e-go').onclick = begin;
  $('#e-copy').onclick = async () => { const b = $('#e-copy'); try { await navigator.clipboard.writeText(text()); b.textContent = '複製好了' } catch { const s = getSelection(), q = document.createRange(); q.selectNodeContents($('#e-rows')); s.removeAllRanges(); s.addRange(q); b.textContent = '已選起來，請自己按複製' } setTimeout(() => { b.textContent = '複製結果' }, 2500) };
  return { run, show, next, done, pause, stop: () => at(''), frame, point, get now() { return { part, t } }, get busy() { return !!part }, get result() { return r }, set result(v) { r = v }, text, rank };
})();
