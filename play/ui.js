// 畫面和操作。規則和 AI 在 engine.js；這裡只負責玩的流程、畫圖、聲音、滑鼠和觸控。
'use strict';
Hockey.Game;                                                   // ai.js 或 engine.js 沒載到就停在這裡，畫面留著「載入失敗」
const $ = q => document.querySelector(q), { FPS, FPD, RB, RM, VMAX, AMAX, SELF, ENT, BALL, NB, NPATH, LIVES, HOLD_S, TIME_LIMIT_S } = RULES;
const COLOR = ['#2f8cff', '#ff5d47', '#ffb020', '#9a7bff'], DARK = ['#1a5fb8', '#c23b29', '#c98408', '#6a4fce'], CALM = matchMedia('(prefers-reduced-motion:reduce)').matches;
const TOUCH = matchMedia('(pointer:coarse)').matches, saved = (k, d) => { try { return JSON.parse(localStorage.getItem('hockey.' + k)) ?? d } catch { return d } };
const keep = (k, v) => { try { localStorage.setItem('hockey.' + k, JSON.stringify(v)) } catch { } };
const RULE_TEXT = ['先進 7 球贏。球在自己這邊最多 7 秒，超過就換對手開球。', '有白圈的是你，隊友是 AI，先進 7 球贏。球在自己這邊滿 7 秒，算被進一球。', '每人 3 條命，兩顆球同時打，最後留下的贏。球在自己那區滿 7 秒也扣一條命。'];
const set = { mode: saved('mode', 0), level: saved('level', 'mid'), mins: saved('mins', TOUCH ? 3 : 7), react: 16, ghost: saved('ghost', false), path: saved('path', false), sound: saved('sound', true) };
if (!LEVELS.some(l => l.id == set.level)) set.level = LEVELS[0].id;

CanvasRenderingContext2D.prototype.roundRect ||= function (l, t, w, h, r) { this.moveTo(l + r, t); this.arcTo(l + w, t, l + w, t + h, r); this.arcTo(l + w, t + h, l, t + h, r); this.arcTo(l, t + h, l, t, r); this.arcTo(l, t, l + w, t, r); this.closePath() };      // 舊手機沒有圓角矩形

// ==== 一場比賽 ====
let state = 'menu', g, human = false, brain = null, tick = 0, wait = 0, target = [0, -.8], before, paths = [], odds = .5, stats;
const brains = {}, rot = k => Hockey.seatRot(g.mode, k), color = k => g.mode == 1 ? k >> 1 : k;
function brainOf(id) {                                         // 每個難度的 AI 選到才載入
  return brains[id] ||= new Promise((ok, no) => {
    const s = document.createElement('script'); s.src = `ai_${id}.js`;
    s.onload = () => ok(Object.assign(new Hockey.Net(AIS[id]), { calm: LEVELS.find(l => l.id == id).calm })); s.onerror = () => { delete brains[id]; no() }; document.head.append(s);
  });
}
function table(withHuman) {
  human = withHuman; g = new Hockey.Game(set.mode); g.dly.fill(set.react); if (human) { g.dly[0] = 0; g.nk[0] = 0 }          // 人有自己的反應時間和手
  g.t = Math.round((TIME_LIMIT_S - set.mins * 60) * FPS); tick = 0; wait = 0; paths = []; odds = .5; target = g.mp[0].slice(); before = snap(); trail = pairsOf(NB); sparks = [];
  stats = { fast: 0, hits: 0, from: g.t }; layout(); board();
}
const pairsOf = n => Array.from({ length: n }, () => []), snap = () => ({ bp: g.bp.slice(), mp: g.mp.slice(), bv: g.bv.slice(), touch: g.touch.slice(), lost: g.lost.slice(), fouls: g.fouls, on: g.on.slice() });
const tools = $('#tools');
function go(s) { state = s; document.body.dataset.state = s; $(s == 'pause' && !wide.matches ? '#slot' : '#side').append(tools) }                    // 手機沒有右邊那欄，暫停時把開關搬進暫停畫面
let order = 0; const goText = t => { $('#go').textContent = t };             // order：第幾次按。等 AI 載入時又按了別的，前一次就不算
async function play(withHuman) {
  const id = set.level, me = ++order; let b; unlock(); document.activeElement?.blur(); say('準備中'); goText('準備中…');
  try { b = await brainOf(id) } catch { if (me == order) { say('AI 載入失敗', '檢查網路後再按一次開始'); goText('載入失敗，檢查網路後再按') } return }
  if (me != order) return;
  brain = b; goText('開始比賽'); table(withHuman); go('play'); wait = withHuman ? 3 * 40 : 20; if (!withHuman) say('');
}
async function demo(again) { const id = set.level; if (!again) { order++; say(''); goText('開始比賽') } go('menu'); table(false); try { const b = await brainOf(id); if (set.level == id) brain = b } catch { } }

function think() {
  const x = [0, 1, 2, 3].map(k => g.on[k] && !(human && k == 0) ? g.look(k) : null);
  x.forEach((v, k) => { if (v) g.cmd[k] = Hockey.toWorld(brain.calm ? Hockey.act(brain, Hockey.hurry(g.mode, v), 0) : Hockey.act(brain, v), rot(k)) });
  const o = human ? 1 : 0; paths = [];
  const v = x[o] || x.find(Boolean), r = x[o] ? rot(o) : rot(x.findIndex(Boolean));
  if (v) for (let b = 0; b < NB; b++) { const q = v.subarray(SELF + 3 * ENT + b * BALL), at = i => Hockey.toWorld([q[i], q[i + 1]], r); if (q[0]) paths.push([at(1), ...Array.from({ length: NPATH }, (_, i) => at(7 + 2 * i))]) }
}
function reach([a, b]) {                                       // 自己那一區裡離 (a, b) 最近的點
  const hx = Hockey.halfX(g.mode) - RM, c = Math.SQRT2 * RM;
  if (g.mode == 2) { const over = (b + Math.abs(a) + c) / 2; if (over > 0) { const s = Math.max(0, Math.abs(a) - over); b = s ? b - over : -c; a = a < 0 ? -s : s } } else b = Math.min(b, -RM);
  return [Math.max(-hx, Math.min(hx, a)), Math.max(b, -1 + RM)];
}
function step() {
  if (wait > 0) { wait--; before = snap(); if (human && tick == 0) { const n = Math.ceil(wait / 40); if (wait % 40 == 39 || wait == 0) { say(n ? String(n) : ''); beep(n ? 440 : 880, .12, .15) } } return }
  if (!brain) return;
  if (tick % FPD == 0) think(); else if (tick % (FPD * (g.mode == 2 ? 15 : 3)) == 2 && state != 'menu') odds = Hockey.chance(g);      // 和「想」錯開，手機才不會一格算太多
  if (human && g.on[0]) {
    const at = g.mp[0], aim = q => { const d = [q[0] - at[0], q[1] - at[1]], L = Math.hypot(...d), s = Math.min(L * FPS * .6, Math.sqrt(2 * AMAX * L) * .9, VMAX) / Math.max(L, 1e-6); return [d[0] * s, d[1] * s] };
    const c = aim(target), next = [at[0] + c[0] / 180, at[1] + c[1] / 180], ok = reach(next);
    g.cmd[0] = Math.hypot(ok[0] - next[0], ok[1] - next[1]) > 1e-6 ? aim(reach(target)) : c;      // 已經頂到中線或牆：不要再往外推，拉回來才不會慢半拍
  }
  before = snap(); g.advance(1); tick++; events();
}
function events() {
  for (let b = 0; b < NB; b++) {
    if (!g.bon[b]) { trail[b] = []; continue }
    const v = Math.hypot(...g.bv[b]), jump = Math.hypot(g.bp[b][0] - before.bp[b][0], g.bp[b][1] - before.bp[b][1]) > .2; if (jump) trail[b] = [];
    trail[b].push(g.bp[b]); if (trail[b].length > 12) trail[b].shift(); stats.fast = Math.max(stats.fast, v); if (jump) continue;
    const turn = Math.hypot(g.bv[b][0] - before.bv[b][0], g.bv[b][1] - before.bv[b][1]);
    if (g.touch[b] != before.touch[b] && turn > .3) { hit(g.bp[b], v, true); if (human && Math.hypot(g.bp[b][0] - g.mp[0][0], g.bp[b][1] - g.mp[0][1]) < RB + RM + .02) { stats.hits++; if (state == 'play') navigator.vibrate?.(8) } }
    else if (turn > .5) hit(g.bp[b], v * .6, false);
  }
  const who = g.lost.findIndex((l, r) => l > before.lost[r]);
  if (who >= 0) {
    const foul = g.fouls > before.fouls, mine = who == 0; wait = 45; flash = 1; flashColor = COLOR[g.mode == 2 ? who : who == 0 ? 1 : 0]; if (!foul) burst(who); board(true);
    if (state != 'menu') {
      if (human) navigator.vibrate?.(mine ? [30, 40, 30] : 40); chime(human && mine ? 'down' : 'up');
      say(g.mode == 2 ? (human || who ? `${who ? ['', '右邊', '上面', '左邊'][who] : '你'}少一條命` : '下面少一條命') : human ? (mine ? '被進球' : '進球！') : '進球！', foul ? '球停太久，滿 7 秒' : '', 750);
    }
  } else if (g.fouls > before.fouls && state != 'menu') { say(g.mode == 2 ? '重新開球' : '換人開球', '球停太久', 900) }
  if (state == 'menu') { if (g.done) demo(true); return }
  if (g.done || human && !g.on[0]) setTimeout(over, 700, g);
}
function over(old) {
  if (old != g || state != 'play') return; const m = g.mode, r = g.rew[0], alive = g.on.reduce((a, b) => a + b, 0), s = Math.round((g.t - stats.from) / FPS);
  let t, u = '';
  if (!human) { t = '打完了'; u = m == 2 ? g.rew.map((v, k) => g.on[k] && v > -.1 ? ['下面', '右邊', '上面', '左邊'][k] : '').filter(Boolean).join('、') + '第一' : `藍色 ${g.lost[2]} 比 ${g.lost[0]} 紅色` }
  else if (m == 2) { t = !g.on[0] ? `第 ${alive + 1} 名` : r > .9 ? '第一名！' : r > -.1 ? '並列第一' : '沒拿到第一'; u = !g.on[0] ? '命用完了' : g.t >= TIME_LIMIT_S * FPS ? '時間到，剩最多命的贏' : '撐到最後的就是你' }
  else { t = r > 0 ? '你贏了！' : r < 0 ? 'AI 贏了' : '平手'; u = `你 ${g.lost[2]} 比 ${g.lost[0]} AI` }
  $('#title').textContent = t; $('#sub').textContent = u; const L = LEVELS.find(l => l.id == set.level);
  facts([['打了多久', `${Math.floor(s / 60)} 分 ${s % 60} 秒`], ['最快的一球', `每秒 ${stats.fast.toFixed(1)} 公尺`], ...(human ? [['你碰到球', `${stats.hits} 次`]] : []), ['對手', `${L.name}（${L.sub}）`]]);
  $('#again').textContent = human ? '再打一場' : '再看一場'; go('over'); say(''); if (human) chime(r > 0 ? 'win' : 'end');
}
function facts(rows) { $('#facts').replaceChildren(...rows.flatMap(([a, b]) => { const t = document.createElement('dt'), d = document.createElement('dd'); t.textContent = a; d.textContent = b; return [t, d] })) }
function pause() { if (state != 'play') return; $('#title').textContent = '暫停'; $('#sub').textContent = ''; facts([]); $('#again').textContent = '繼續'; go('pause') }

// ==== 記分板 ====
const SEG = ['M3 0h14l-3 4H6z', 'M20 2v15l-2 2-2-2V6z', 'M20 23v15l-4-4V23l2-2z', 'M3 40h14l-3-4H6z', 'M0 23v15l4-4V23l-2-2z', 'M0 2v15l2 2 2-2V6z', 'M4 20l2-2h8l2 2-2 2H6z'], ON = ['012345', '12', '01643', '01623', '5612', '05623', '056423', '012', '0123456', '012356'];
const led = (n, c) => `<svg class="led" viewBox="0 0 20 40" style="color:${c}" role="img" aria-label="${n}">${SEG.map((d, i) => `<path d="${d}"${ON[n].includes(i) ? ' class="on"' : ''}/>`).join('')}</svg>`;
function board() {
  const n = g.mode == 2 ? [0, 1, 2, 3].map(k => `<span class="life${g.on[k] ? '' : ' out'}"><span>${k ? ['', '右', '上', '左'][k] : human ? '你' : '下'}</span><i style="color:${COLOR[k]}">${[0, 1, 2].map(i => `<b${i < LIVES - g.lost[k] ? ' class="on"' : ''}></b>`).join('')}</i></span>`).join('')
    : `<span class="who">${human ? (g.mode ? '你們' : '你') : '藍'}</span>${led(Math.min(9, g.lost[2]), COLOR[0])}${led(Math.min(9, g.lost[0]), COLOR[1])}<span class="who">${human ? 'AI' : '紅'}</span>`;
  $('#score').innerHTML = n;
}
let callEnd = 0; function say(t, sub = '', ms = 0) { const c = $('#call'); c.textContent = t; if (sub) { const s = document.createElement('small'); s.textContent = sub; c.append(s) } c.classList.toggle('show', !!t); callEnd = ms ? performance.now() + ms : 0 }

// ==== 聲音（程式合成，不用下載）====
let A = null; function unlock() { try { A = A || new (window.AudioContext || window.webkitAudioContext)(); A.resume?.() } catch { } }
function beep(f, d, v, type = 'sine', to = f) { if (!A || !set.sound || state == 'menu') return; const o = A.createOscillator(), q = A.createGain(), t = A.currentTime; o.type = type; o.frequency.setValueAtTime(f, t); o.frequency.exponentialRampToValueAtTime(to, t + d); q.gain.setValueAtTime(v, t); q.gain.exponentialRampToValueAtTime(.001, t + d); o.connect(q).connect(A.destination); o.start(); o.stop(t + d) }
const chime = k => ({ up: [523, 784], down: [330, 220], win: [523, 659, 784, 1047], end: [392, 330] })[k].forEach((f, i) => setTimeout(beep, i * 120, f, .3, .2));
let lastHit = 0; function hit(p, v, mallet) { const n = performance.now(), s = Math.min(1, v / 5); if (n - lastHit > 45) { lastHit = n; if (mallet) beep(260 + 420 * s, .07, .06 + .3 * s * s, 'triangle', 160); else beep(900, .03, .03 + .08 * s, 'square', 500) } if (!CALM && s > .25) spark(p, s) }

// ==== 畫圖 ====
const cv = $('#c'), x = cv.getContext('2d'), back = document.createElement('canvas'), wide = matchMedia('(min-width:1000px)');
let U = 1, cx = 0, cy = 0, dpr = 1, trail = pairsOf(NB), sparks = [], flash = 0, flashColor = '#fff', backKey = '';
const X = a => cx + a * U, Y = a => cy - a * U, RIM = .06;
function layout() {
  const r = $('#field').getBoundingClientRect(), hx = Hockey.halfX(g.mode), low = TOUCH ? 34 : 0;                       // 觸控時下面留一點，手指才不會跑出畫面
  dpr = Math.min(devicePixelRatio || 1, 2); U = Math.max(20, Math.min(r.width / (2 * hx + 2 * RIM), (r.height - low) / (2 + 2 * RIM))); const w = U * (2 * hx + 2 * RIM), h = U * (2 + 2 * RIM);
  if (cv.width != Math.round(w * dpr) || cv.height != Math.round(h * dpr)) { cv.width = back.width = Math.round(w * dpr); cv.height = back.height = Math.round(h * dpr); cv.style.width = w + 'px'; cv.style.height = h + 'px'; cv.style.marginBottom = low + 'px' }
  cx = w / 2; cy = h / 2; backKey = '';
}
function drawBack() {                                          // 桌子不會動，畫一次存起來
  const m = g.mode, key = [m, cv.width, cv.height, g.on].join(); if (key == backKey) return; backKey = key;
  const q = back.getContext('2d'), hx = Hockey.halfX(m), rc = Hockey.cornerR(m), gh = Hockey.goalHalf(m), box = (e, r) => { q.beginPath(); q.roundRect(X(-hx - e), Y(1 + e), 2 * (hx + e) * U, 2 * (1 + e) * U, r * U) };
  q.setTransform(dpr, 0, 0, dpr, 0, 0); q.clearRect(0, 0, back.width, back.height);
  box(RIM, rc + RIM); q.fillStyle = '#1a2740'; q.fill(); box(.018, rc + .018); q.fillStyle = '#0c1524'; q.fill();
  box(0, rc); q.save(); q.clip(); q.fillStyle = '#f1f5fa'; q.fill();
  q.fillStyle = '#d5dfeb'; for (let a = -hx + .05; a < hx; a += .1) for (let b = -.95; b < 1; b += .1) { q.beginPath(); q.arc(X(a), Y(b), Math.max(.8, .005 * U), 0, 7); q.fill() }       // 出風孔
  q.lineWidth = .012 * U; q.strokeStyle = '#e88f84';
  if (m == 2) { q.beginPath(); q.moveTo(X(-1), Y(-1)); q.lineTo(X(1), Y(1)); q.moveTo(X(-1), Y(1)); q.lineTo(X(1), Y(-1)); q.stroke() } else { q.beginPath(); q.moveTo(X(-hx), Y(0)); q.lineTo(X(hx), Y(0)); q.stroke() }
  q.beginPath(); q.arc(X(0), Y(0), .16 * U, 0, 7); q.fillStyle = '#f1f5fa'; q.fill(); q.stroke();
  for (let r = 0; r < 4; r++) { if (m != 2 && r % 2) continue; q.save(); q.translate(X(0), Y(0)); q.rotate(-r * Math.PI / 2); q.beginPath(); q.arc(0, U, (gh + .06) * U, Math.PI, 0); q.strokeStyle = m == 2 && !g.on[r] ? '#c6d0dd' : COLOR[m == 2 ? r : r >> 1]; q.globalAlpha = .45; q.stroke(); q.restore() }
  q.restore();
  for (let r = 0; r < 4; r++) {                                // 球門和邊框的燈
    if (m != 2 && r % 2) continue; const live = m != 2 || g.on[r], c = COLOR[m == 2 ? r : r >> 1]; q.save(); q.translate(X(0), Y(0)); q.rotate(-r * Math.PI / 2);
    if (live) { q.fillStyle = '#05090f'; q.fillRect(-gh * U, U - 1, 2 * gh * U, RIM * U + 2); q.fillStyle = c; q.fillRect(-gh * U, (1 + RIM - .016) * U, 2 * gh * U, .016 * U); for (const s of [-1, 1]) { q.beginPath(); q.arc(s * gh * U, U + .006 * U, .014 * U, 0, 7); q.fill() } }
    q.restore();
  }
}
const disc = (p, r, f, a = 1) => { x.globalAlpha = a; x.fillStyle = f; x.beginPath(); x.arc(X(p[0]), Y(p[1]), r * U, 0, 7); x.fill(); x.globalAlpha = 1 };
function mallet(p, c) { disc([p[0] + .008, p[1] - .014], RM * 1.04, '#0b1a30', .22); disc(p, RM, DARK[c]); disc(p, RM * .9, COLOR[c]); disc(p, RM * .58, DARK[c]); disc([p[0], p[1] + .004], RM * .42, COLOR[c]); disc([p[0] - .008, p[1] + .014], RM * .14, '#fff', .65) }
function spark(p, s) { for (let i = 0, n = 4 + 6 * s; i < n; i++) { const a = Math.random() * 6.28, v = (.4 + Math.random()) * s * 1.6; sparks.push([p[0], p[1], Math.cos(a) * v, Math.sin(a) * v, 1, '#5b7ea8']) } }
function burst(who) { if (CALM) return; const e = Hockey.toWorld([0, -.98], who), c = COLOR[g.mode == 2 ? who : who == 0 ? 1 : 0]; for (let i = 0; i < 46; i++) { const d = Hockey.toWorld([(Math.random() - .5) * 2.2, .3 + Math.random() * 1.8], who); sparks.push([e[0], e[1], d[0], d[1], 1.3, c]) } }
function render(f, dt) {
  drawBack(); x.setTransform(1, 0, 0, 1, 0, 0); x.clearRect(0, 0, cv.width, cv.height); x.drawImage(back, 0, 0); x.setTransform(dpr, 0, 0, dpr, 0, 0);
  const mix = (a, b) => a && Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) < .3 ? [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f] : b, ai = human ? 1 : 0, show = state != 'menu';
  if (set.path && show) for (const p of paths) { x.strokeStyle = '#12a06a'; x.lineWidth = .012 * U; x.lineCap = 'round'; x.setLineDash([.001 * U, .028 * U]); x.beginPath(); p.forEach((q, i) => i ? x.lineTo(X(q[0]), Y(q[1])) : x.moveTo(X(q[0]), Y(q[1]))); x.stroke(); x.setLineDash([]) }
  if (set.ghost && show) {                                     // AI 這一刻真正看到的畫面
    const s = g.past(g.dly[ai]), o = g.past(g.dly[ai] + 1); s.bp.forEach((p, b) => s.bon[b] && disc(mix(o.bon[b] && o.bp[b], p), RB, '#10192a', .25));
    s.mp.forEach((p, k) => { if (s.on[k] && k != ai) { const q = mix(o.mp[k], p); disc(q, RM, COLOR[color(k)], .22); x.strokeStyle = COLOR[color(k)]; x.lineWidth = 2; x.setLineDash([5, 5]); x.beginPath(); x.arc(X(q[0]), Y(q[1]), RM * U, 0, 7); x.stroke(); x.setLineDash([]) } });
  }
  for (let b = 0; b < NB; b++) if (g.bon[b]) {
    const p = mix(before.bp[b], g.bp[b]), v = Math.hypot(...g.bv[b]); if (!CALM) trail[b].forEach((q, i, t) => disc(q, RB * (.3 + .6 * i / t.length), '#3f74b8', .03 + .05 * Math.min(1, v / 4)));
    disc([p[0] + .006, p[1] - .01], RB * 1.03, '#0b1a30', .25); disc(p, RB, '#141d2c'); disc(p, RB * .74, '#2a3a55'); disc(p, RB * .5, '#141d2c');
    const left = HOLD_S - g.hold[b] / FPS; if (left < 4 && show) { x.strokeStyle = '#e0483e'; x.lineWidth = .014 * U; x.beginPath(); x.arc(X(p[0]), Y(p[1]), RB * 1.6 * U, -Math.PI / 2, -Math.PI / 2 + Math.max(0, left) / HOLD_S * 2 * Math.PI); x.stroke(); x.fillStyle = '#c7362c'; x.font = `800 ${.08 * U}px system-ui`; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(Math.ceil(left), X(p[0]), Y(p[1]) - RB * 2.9 * U) }
  }
  g.mp.forEach((p, k) => g.on[k] && mallet(mix(before.mp[k], p), color(k)));
  if (human && g.mode == 1 && show) { const p = mix(before.mp[0], g.mp[0]); x.strokeStyle = '#fff'; x.lineWidth = .014 * U; x.beginPath(); x.arc(X(p[0]), Y(p[1]), RM * .95 * U, 0, 7); x.stroke() }       // 隊友也是藍色，白圈的是自己
  sparks = sparks.filter(s => (s[4] -= dt * 2.4) > 0); for (const s of sparks) { s[0] += s[2] * dt; s[1] += s[3] * dt; s[2] *= .96; s[3] *= .96; disc(s, .009 * Math.min(1, s[4] + .3), s[5], Math.min(1, s[4])) }
  if (flash > 0) { x.globalAlpha = flash * .22; x.fillStyle = flashColor; x.fillRect(0, 0, cv.width, cv.height); x.globalAlpha = 1; flash -= dt * 2 }
}
let clockText = '', oddsText = '';
function texts() {
  const sec = Math.max(0, Math.ceil(TIME_LIMIT_S - g.t / FPS)), t = `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, '0')}`; if (t != clockText) { $('#clock').textContent = clockText = t; $('#clock').classList.toggle('low', sec <= 15) }
  const o = `AI 估${human ? '你' : '藍色'}${g.mode == 2 ? '拿第一' : '贏'}的機會 ${Math.round(odds * 100)}%`; if (o != oddsText) { $('#odds span').textContent = oddsText = o; $('#odds i').style.width = odds * 100 + '%' }
  if (callEnd && performance.now() > callEnd) say('');
}
let last = 0, acc = 0; const flat = matchMedia('(max-width:999px) and (max-height:480px) and (orientation:landscape)');       // 和 style.css 蓋住球桌的條件一樣
function loop(now) {
  requestAnimationFrame(loop); if (state == 'play' && flat.matches) pause(); const dt = Math.min(.1, (now - last) / 1000); last = now;
  if (state == 'play' || state == 'menu') { acc += dt * FPS; let n = 0; while (acc >= 1 && n < 6) { step(); acc--; n++ } if (acc > 1) acc = 0 }
  render(Math.min(1, acc), dt); texts();
}

// ==== 操作 ====
function point(e) {
  const r = cv.getBoundingClientRect(), up = e.pointerType == 'mouse' ? 0 : Math.min(46, RM * U + 28);                    // 用手指時，擊球器在手指上面一點，才看得到
  target = [(e.clientX - r.left - cx) / U, -(e.clientY - up - r.top - cy) / U];
}
let fingers = [];                                              // 按著的手指，照先後；只跟最後按下去的那一根，不然兩根手指會把擊球器拉來拉去
addEventListener('pointerdown', e => { if (e.pointerType != 'mouse') fingers = [...fingers.filter(i => i != e.pointerId), e.pointerId] }, true);
for (const n of ['pointerup', 'pointercancel']) addEventListener(n, e => { fingers = fingers.filter(i => i != e.pointerId) }, true);
for (const n of ['pointerdown', 'pointermove']) addEventListener(n, e => {      // 滑鼠跑到旁邊的選單上也繼續跟
  if (state != 'play' || !human) return;
  if (e.pointerType != 'mouse') { if (!e.target.closest('#stage') || e.target.closest('button')) return; e.preventDefault(); if (fingers.length && e.pointerId != fingers[fingers.length - 1]) return }
  point(e);
});
document.addEventListener('touchmove', e => { if (state == 'play' && e.target.closest?.('#stage')) e.preventDefault() }, { passive: false });
const radios = (box, key, after) => box.addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; set[key] = isNaN(b.dataset.v) ? b.dataset.v : +b.dataset.v; keep(key, set[key]); show(); after?.() });
function show() {
  for (const [q, k] of [['#modes', 'mode'], ['#levels', 'level'], ['#mins', 'mins']]) for (const b of $(q).children) b.setAttribute('aria-checked', b.dataset.v == String(set[k]));
  $('#rule').textContent = (TOUCH ? '手指按住球桌拖動，' : '移動滑鼠，') + '藍色的就跟著走。' + RULE_TEXT[set.mode]; for (const k of ['ghost', 'path', 'sound']) $('#' + k).checked = set[k];
  const s = set.react / FPS; $('#react').value = set.react; $('#rv').textContent = s.toFixed(2) + ' 秒'; $('#rnote').textContent = s < .1 ? '比任何人都快' : s < .19 ? '比一般人快' : s < .25 ? '和同齡人差不多' : s < .29 ? '考試用的設定，比同齡人的平均慢一點' : '比一般人慢很多';
}
$('#levels').innerHTML = LEVELS.map(l => `<button data-v="${l.id}" role="radio">${l.name}<small>${l.sub}</small></button>`).join('');
radios($('#modes'), 'mode', () => demo()); radios($('#levels'), 'level', () => demo()); radios($('#mins'), 'mins', () => state == 'menu' && demo());
$('#go').onclick = () => play(true); $('#watch').onclick = () => play(false); $('#pause').onclick = $('#pause').onpointerdown = pause; $('#home').onclick = () => { say(''); demo() };
$('#again').onclick = () => { if (state == 'pause') { unlock(); go('play'); last = performance.now() } else play(human) };
for (const k of ['ghost', 'path', 'sound']) $('#' + k).onchange = e => { set[k] = e.target.checked; keep(k, set[k]) };
$('#react').oninput = e => { set.react = +e.target.value; show(); if (g) g.dly = g.dly.map((d, k) => human && k == 0 ? 0 : set.react) };
let tabbed = false; addEventListener('pointerdown', () => { tabbed = false }, true);                // 用 Tab 鍵選到按鈕時，空白鍵留給那個按鈕
addEventListener('keydown', e => { const k = e.key.toLowerCase(); if (k == 'tab') tabbed = true; if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return; if (k == ' ' && (state == 'play' || state == 'pause' && !(tabbed && e.target.closest?.('button,input')))) { e.preventDefault(); document.activeElement?.blur(); state == 'play' ? pause() : $('#again').click() } if (k == 'r' && state != 'menu') play(human); if (k == 'g') $('#ghost').click(); if (k == 'p') $('#path').click() });
document.addEventListener('visibilitychange', () => { if (document.hidden) pause() }); addEventListener('blur', pause);
addEventListener('resize', layout); wide.addEventListener('change', () => { go(state); layout() });
show(); demo(); requestAnimationFrame(loop);
