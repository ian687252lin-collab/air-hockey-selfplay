// 畫圖：球桌、邊框的燈、球、擊球器、特效，還有「AI 在想什麼」。只看場面，不改比賽。
'use strict';
Hockey.Game;                                                   // ai.js 或 engine.js 沒載到就停在這裡，畫面留著「載入失敗」
const { NP, NB, FPS, RB, RM, VMAX, AMAX, SELF, ENT, BALL, NPATH, LIVES, HOLD_S, TIME_LIMIT_S, WIN_GOALS, DIRS } = RULES;
const $ = q => document.querySelector(q), clamp = (v, a, b) => Math.min(Math.max(v, a), b);
const COLOR = ['#2f8cff', '#ff5d47', '#ffb020', '#9a7bff'], DARK = ['#1a5fb8', '#c23b29', '#c98408', '#6a4fce'];
const CALM = matchMedia('(prefers-reduced-motion:reduce)').matches, TOUCH = matchMedia('(pointer:coarse)').matches;
const team = (m, k) => m == 1 ? k >> 1 : k, goalOf = (m, r) => m == 2 ? r : r >> 1;            // 座位 k 是什麼顏色；球門 r 是誰的（顏色）
CanvasRenderingContext2D.prototype.roundRect ||= function (l, t, w, h, r) { this.moveTo(l + r, t); this.arcTo(l + w, t, l + w, t + h, r); this.arcTo(l + w, t + h, l, t + h, r); this.arcTo(l, t + h, l, t, r); this.arcTo(l, t, l + w, t, r); this.closePath() };      // 舊手機沒有圓角矩形

const cv = $('#c'), x = cv.getContext('2d'), back = document.createElement('canvas'), RIM = .06;
let U = 1, cx = 0, cy = 0, dpr = 1, backKey = '', lamps = [];
const X = a => cx + a * U, Y = a => cy - a * U;

// ==== 球桌（不會動，畫一次存起來）====
function layout() {
  const box = $('#field'), strip = $('#strip'), hx = Hockey.halfX(g.mode), low = TOUCH ? 34 : 0;                       // 觸控時下面留一點，手指才不會跑出畫面
  const fit = beside => { strip.classList.toggle('beside', beside); const r = box.getBoundingClientRect(); U = Math.max(20, Math.min(r.width / (2 * hx + 2 * RIM), (r.height - low) / (2 + 2 * RIM))); return (r.width - U * (2 * hx + 2 * RIM)) / 2 };      // 傳回桌子一邊空多少
  dpr = Math.min(devicePixelRatio || 1, 2); strip.style = ''; const side = fit(!strip.hidden); if (side < 140) fit(false); else if (!strip.hidden) Object.assign(strip.style, { top: box.offsetTop + 'px', left: box.offsetLeft + Math.max(0, side - 314) + 'px', width: Math.min(300, side - 14) + 'px' });        // 重現實驗的說明：桌子旁邊夠寬就放旁邊，桌子才不會被擠小
  const w = U * (2 * hx + 2 * RIM), h = U * (2 + 2 * RIM);
  if (cv.width != Math.round(w * dpr) || cv.height != Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
    cv.style.width = w + 'px'; cv.style.height = h + 'px'; cv.style.marginBottom = low + 'px';
  }
  cx = w / 2; cy = h / 2; backKey = ''; lamps = lampsOf(g.mode);
}
function lampsOf(m) {                                          // 沿著邊框走一圈放燈，球門的開口不放
  const e = RIM * .56, hx = Hockey.halfX(m) + e, r = Hockey.cornerR(m) + e, a = hx - r, b = 1 + e - r, arc = r * Math.PI / 2, all = 4 * (a + b) + 4 * arc, n = Math.round(all / .062), out = [];
  const parts = [[2 * a, t => [-a + t, -1 - e]], [arc, t => [a + r * Math.sin(t / r), -b - r * Math.cos(t / r)]], [2 * b, t => [hx, -b + t]], [arc, t => [a + r * Math.cos(t / r), b + r * Math.sin(t / r)]],
    [2 * a, t => [a - t, 1 + e]], [arc, t => [-a - r * Math.sin(t / r), b + r * Math.cos(t / r)]], [2 * b, t => [-hx, b - t]], [arc, t => [-a - r * Math.cos(t / r), -b - r * Math.sin(t / r)]]];
  for (let i = 0; i < n; i++) {
    let t = i * all / n, k = 0; while (t > parts[k][0]) t -= parts[k++][0];
    const p = parts[k][1](t); let side = 0, low = 9;
    for (let q = 0; q < 4; q++) { if (m != 2 && q % 2) continue; const u = Hockey.toEgo(p, q); if (u[1] < low) { low = u[1]; side = q } }
    if (Math.abs(Hockey.toEgo(p, side)[0]) > Hockey.goalHalf(m) + .03 || low > -1) out.push({ p, side: goalOf(m, side), at: i / n });
  }
  return out;
}
// on：誰還在場上（出局的人沒有球門）；fine：畫細幾倍，重播拉近時線才不會糊
function drawBack(on = g.on, fine = 1) {
  const m = g.mode, key = [m, cv.width, cv.height, on, fine].join(); if (key == backKey) return; backKey = key; back.width = Math.round(cv.width * fine); back.height = Math.round(cv.height * fine);
  const q = back.getContext('2d'), hx = Hockey.halfX(m), rc = Hockey.cornerR(m), gh = Hockey.goalHalf(m), box = (e, r) => { q.beginPath(); q.roundRect(X(-hx - e), Y(1 + e), 2 * (hx + e) * U, 2 * (1 + e) * U, r * U) };
  q.setTransform(dpr * fine, 0, 0, dpr * fine, 0, 0);
  box(RIM, rc + RIM); q.fillStyle = '#1a2740'; q.fill(); box(.014, rc + .014); q.fillStyle = '#0c1524'; q.fill();
  for (const l of lamps) { q.beginPath(); q.arc(X(l.p[0]), Y(l.p[1]), .0095 * U, 0, 7); q.fillStyle = '#0d1626'; q.fill() }
  box(0, rc); q.save(); q.clip();
  const shine = q.createLinearGradient(X(-hx), Y(1), X(hx), Y(-1)); shine.addColorStop(0, '#f6f9fd'); shine.addColorStop(.5, '#eef3f9'); shine.addColorStop(1, '#f6f9fd'); q.fillStyle = shine; q.fill();
  q.fillStyle = '#d5dfeb'; for (let a = -hx + .05; a < hx; a += .1) for (let b = -.95; b < 1; b += .1) { q.beginPath(); q.arc(X(a), Y(b), Math.max(.8, .005 * U), 0, 7); q.fill() }       // 出風孔
  q.lineWidth = .012 * U; q.strokeStyle = '#e88f84';
  if (m == 2) { q.beginPath(); q.moveTo(X(-1), Y(-1)); q.lineTo(X(1), Y(1)); q.moveTo(X(-1), Y(1)); q.lineTo(X(1), Y(-1)); q.stroke() } else { q.beginPath(); q.moveTo(X(-hx), Y(0)); q.lineTo(X(hx), Y(0)); q.stroke() }
  q.beginPath(); q.arc(X(0), Y(0), .16 * U, 0, 7); q.fillStyle = '#f1f5fa'; q.fill(); q.stroke();
  const each = f => { for (let r = 0; r < 4; r++) if (m == 2 || r % 2 == 0) { q.save(); q.translate(X(0), Y(0)); q.rotate(-r * Math.PI / 2); f(COLOR[goalOf(m, r)], m != 2 || on[r]); q.restore() } };
  each((c, live) => { q.beginPath(); q.arc(0, U, (gh + .06) * U, Math.PI, 0); q.strokeStyle = live ? c : '#c6d0dd'; q.globalAlpha = .45; q.stroke() });
  q.restore();
  each((c, live) => {                                          // 球門
    if (!live) return; q.fillStyle = '#05090f'; q.fillRect(-gh * U, U - 1, 2 * gh * U, RIM * U + 2); q.fillStyle = c; q.fillRect(-gh * U, (1 + RIM - .016) * U, 2 * gh * U, .016 * U);
    for (const s of [-1, 1]) { q.beginPath(); q.arc(s * gh * U, U + .006 * U, .014 * U, 0, 7); q.fill() }
  });
}

// ==== 特效 ====
let trail = [], sparks = [], rings = [], sinks = [], flash = 0, flashColor = '#fff', glow = null, shake = 0;
function clean() { trail = Array.from({ length: NB }, () => []); sparks = []; rings = []; sinks = []; flash = 0; glow = null; shake = 0 }
function spark(p, s) { if (CALM) return; rings.push({ p, s, t: 1 }); for (let i = 0, n = 4 + 7 * s; i < n; i++) { const a = Math.random() * 6.28, v = (.4 + Math.random()) * s * 1.7; sparks.push([p[0], p[1], Math.cos(a) * v, Math.sin(a) * v, 1, s > .75 ? '#ff8a3d' : '#5b7ea8']) } }
function mouth(r, p, v) {                                      // 進球前一格球在 p、速度 v：再過 t 格，從球門線的哪裡進去。最後一格才被碰到的（方向不對），就當作直直進去
  const e = Hockey.toEgo(p, r), u = Hockey.toEgo(v, r), w = Hockey.goalHalf(g.mode) - RB, t = (e[1] + 1) / -u[1], a = e[0] + u[0] * t, ok = u[1] < 0 && t < 1.5 / FPS && Math.abs(a) < w + .03;
  return { p: Hockey.toWorld([clamp(ok ? a : e[0], -w, w), -1], r), v: ok ? v : Hockey.toWorld([0, -2], r), t: ok ? Math.max(.05, t * FPS) : 1 };
}
function cheer(r, color, ball) {                               // 球進了球門 r：球掉進去、噴彩色的點、邊框的燈亮起來
  const into = ball && mouth(r, ball.p, ball.v), e = into ? into.p : Hockey.toWorld([0, -.98], r);
  flash = 1; flashColor = color; glow = { color, at: performance.now() }; if (into) sinks.push({ ...into, t: 1 }); if (CALM) return; shake = 1;
  for (let i = 0; i < 60; i++) { const d = Hockey.toWorld([(Math.random() - .5) * 2.4, .3 + Math.random() * 2], r); sparks.push([e[0] + (Math.random() - .5) * .1, e[1], d[0], d[1], 1.4, i % 4 ? color : '#ffffff']) }
}

const disc = (p, r, f, a = 1) => { x.globalAlpha = a; x.fillStyle = f; x.beginPath(); x.arc(X(p[0]), Y(p[1]), r * U, 0, 7); x.fill(); x.globalAlpha = 1 };
const circle = (p, r, c, w, a = 1) => { x.globalAlpha = a; x.strokeStyle = c; x.lineWidth = w * U; x.beginPath(); x.arc(X(p[0]), Y(p[1]), r * U, 0, 7); x.stroke(); x.globalAlpha = 1 };
function mallet(p, c) { disc([p[0] + .008, p[1] - .014], RM * 1.04, '#0b1a30', .22); disc(p, RM, DARK[c]); disc(p, RM * .9, COLOR[c]); disc(p, RM * .58, DARK[c]); disc([p[0], p[1] + .004], RM * .42, COLOR[c]); disc([p[0] - .008, p[1] + .014], RM * .14, '#fff', .65) }
function puck(p, k = 1, a = 1) { disc([p[0] + .006, p[1] - .01], RB * 1.03 * k, '#0b1a30', .25 * a); disc(p, RB * k, '#141d2c', a); disc(p, RB * .74 * k, '#2a3a55', a); disc(p, RB * .5 * k, '#141d2c', a) }
function tail(t, p, v, a = 1) {                                // 球的尾巴：越快越長、越偏橘色；a：多明顯
  const q = [...t, p], n = q.length - 1; if (n < 2 || v < .4) return;
  const L = [], R = [], h = clamp((v - 1.5) / 3.5, 0, 1), c = [[63, 255], [116, 122], [184, 47]].map(([a, b]) => Math.round(a + (b - a) * h)).join(); let nx = 0, ny = 1;
  for (let i = 0; i <= n; i++) {
    const a = q[Math.max(0, i - 1)], b = q[Math.min(n, i + 1)], dx = b[0] - a[0], dy = b[1] - a[1], l = Math.hypot(dx, dy), w = RB * .9 * i / n; if (l > 1e-5) { nx = -dy / l; ny = dx / l }
    L.push([q[i][0] + nx * w, q[i][1] + ny * w]); R.push([q[i][0] - nx * w, q[i][1] - ny * w]);
  }
  const s = x.createLinearGradient(X(q[0][0]), Y(q[0][1]), X(p[0]), Y(p[1])); s.addColorStop(0, `rgba(${c},0)`); s.addColorStop(1, `rgba(${c},${((.16 + .3 * h) * a).toFixed(3)})`);
  x.fillStyle = s; x.beginPath(); [...L, ...R.reverse()].forEach((u, i) => i ? x.lineTo(X(u[0]), Y(u[1])) : x.moveTo(X(u[0]), Y(u[1]))); x.fill();
}
function lights(now, on = g.on) {
  const G = glow && now - glow.at < 1600 ? glow : null;
  for (const l of lamps) {
    let c = COLOR[l.side], a = .3; if (g.mode == 2 && !on[l.side]) a = .06;
    if (G) { c = G.color; a = CALM ? .9 : .2 + .8 * Math.max(0, Math.cos((l.at * 3 - (now - G.at) / 420) * 6.283)) } else if (state == 'menu' && !CALM) a = .15 + .3 * (1 + Math.cos((l.at * 2 - now / 5000) * 6.283));
    disc(l.p, .0095, c, a); if (a > .5) disc(l.p, .021, c, .3 * a);
  }
}

// ==== AI 在想什麼（座位 k 的 AI）====
const dash = (on, off) => x.setLineDash([on * U, off * U]);
function pathsOf(view, k) {                                    // 算好的球路（程式算好給它看的）：沒人碰的話，球接下來 1 秒會去哪裡
  const r = Hockey.seatRot(g.mode, k), out = [];
  for (let b = 0; b < NB; b++) { const q = view.subarray(SELF + 3 * ENT + b * BALL), at = i => Hockey.toWorld([q[i], q[i + 1]], r); if (q[0]) out.push([at(1), ...Array.from({ length: NPATH }, (_, i) => at(7 + 2 * i))]) }
  return out;
}
function drawPath(view, k) {
  x.strokeStyle = '#12a06a'; x.lineWidth = .012 * U; x.lineCap = 'round'; dash(.001, .028);
  for (const path of pathsOf(view, k)) { x.beginPath(); path.forEach((p, i) => i ? x.lineTo(X(p[0]), Y(p[1])) : x.moveTo(X(p[0]), Y(p[1]))); x.stroke() }
  x.setLineDash([]);
}
function drawGhost(k, mix) {                                   // 它這一刻真正看到的畫面
  const s = g.past(g.dly[k]), o = g.past(g.dly[k] + 1), m = g.mode, talk = m == 1 && (g.vw[k] & 2);
  s.bp.forEach((p, b) => s.bon[b] && disc(mix(o.bon[b] && o.bp[b], p), RB, '#10192a', .25));
  s.mp.forEach((p, j) => { if (!s.on[j] || j == k || talk && j == (k ^ 1)) return; const q = mix(o.mp[j], p), c = COLOR[team(m, j)]; disc(q, RM, c, .22); dash(.012, .012); circle(q, RM, c, .005); x.setLineDash([]) });
}
function drawWish(p, k, mind) {                                // 它想往哪動：花瓣越長越想去；箭頭是真的選的
  const w = mind.wish ||= Hockey.wish(mind.score), r = Hockey.seatRot(g.mode, k) * Math.PI / 2, c = COLOR[team(g.mode, k)], top = Math.max(...w.dir, .12), px = X(p[0]), py = Y(p[1]), half = Math.PI / DIRS * .82;
  x.fillStyle = c; x.globalAlpha = .38;
  w.dir.forEach((v, i) => { if (v < .004) return; const a = -(r + 2 * Math.PI * i / DIRS), len = (RM + .02 + .2 * Math.sqrt(v / top) * Math.min(1, .45 + top)) * U; x.beginPath(); x.moveTo(px, py); x.arc(px, py, len, a - half, a + half); x.fill() });
  x.globalAlpha = 1; const s = Math.hypot(...mind.cmd) / VMAX; if (s < .01) return;
  const d = Hockey.toWorld(mind.cmd, Hockey.seatRot(g.mode, k)), a = -Math.atan2(d[1], d[0]), L = (RM + .05 + .16 * s) * U, h = .028 * U;
  x.save(); x.translate(px, py); x.rotate(a); x.lineCap = x.lineJoin = 'round';
  for (const [col, w2] of [['#fff', .026], [DARK[team(g.mode, k)], .014]]) { x.strokeStyle = col; x.lineWidth = w2 * U; x.beginPath(); x.moveTo(RM * U, 0); x.lineTo(L, 0); x.moveTo(L - h, -h * .8); x.lineTo(L, 0); x.lineTo(L - h, h * .8); x.stroke() }
  x.restore();
}

// ==== 一張畫面 ====
// a、b：上一格和這一格的場面，f：走到兩格中間的哪裡，dt：過了幾秒。mind：要畫想法的座位（-1 = 不畫）；cam：重播的鏡頭 { p 對著哪裡, z 拉近幾倍, fine 桌子畫細幾倍 }
function render(a, b, f, dt, mind = -1, cam = null) {
  const now = performance.now(), w = cv.width / dpr, h = cv.height / dpr, z = cam ? cam.z : 1; let fx = w / 2, fy = h / 2;
  if (cam) { fx = clamp(X(cam.p[0]), w / 2 / z, w - w / 2 / z); fy = clamp(Y(cam.p[1]), h / 2 / z, h - h / 2 / z) }
  const j = shake > 0 ? 7 * shake * shake : 0, jx = j * Math.sin(now / 17), jy = j * Math.cos(now / 23); shake = Math.max(0, shake - dt * 3.2);
  drawBack(b.on, cam ? cam.fine : 1); x.imageSmoothingQuality = 'high'; x.setTransform(1, 0, 0, 1, 0, 0); x.clearRect(0, 0, cv.width, cv.height); x.setTransform(dpr * z, 0, 0, dpr * z, dpr * (w / 2 - fx * z + jx), dpr * (h / 2 - fy * z + jy)); x.drawImage(back, 0, 0, w, h); lights(now, b.on);
  const mix = (p, q) => p && Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]) < .3 ? [p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f] : q;      // 重新開球是跳過去，不要畫成飛過去
  const eye = mind >= 0 && b.on[mind] ? seats[mind] : null;
  if (eye?.view && lit('path')) drawPath(eye.view, mind);
  if (eye && lit('ghost')) drawGhost(mind, mix);
  for (const s of sinks) { s.t -= dt * 4; if (s.t > 0) { const k = .036 * (1 - s.t * s.t) / Math.hypot(...s.v); puck([s.p[0] + s.v[0] * k, s.p[1] + s.v[1] * k], .55 + .45 * s.t, Math.min(1, 1.6 * s.t)) } } sinks = sinks.filter(s => s.t > 0);      // 停在球門的洞裡，不飛出桌子
  for (let i = 0; i < NB; i++) if (b.bon[i]) {
    const p = mix(a.bp[i], b.bp[i]), v = Math.hypot(...b.bv[i]); const sunk = b.sunk === i; if (!CALM) tail(trail[i], p, v, sunk ? b.left : 1); if (!sunk) puck(p);                    // sunk：重播時已經掉進球門的球，只剩越來越淡的尾巴
    const left = HOLD_S - b.hold[i] / FPS;                     // 球在同一邊快滿 7 秒：倒數
    if (left < 4 && state != 'menu') { x.strokeStyle = '#e0483e'; x.lineWidth = .014 * U; x.beginPath(); x.arc(X(p[0]), Y(p[1]), RB * 1.6 * U, -Math.PI / 2, -Math.PI / 2 + Math.max(0, left) / HOLD_S * 2 * Math.PI); x.stroke(); x.fillStyle = '#c7362c'; x.font = `800 ${.08 * U}px system-ui`; x.textAlign = 'center'; x.textBaseline = 'middle'; x.fillText(Math.max(1, Math.ceil(left)), X(p[0]), Y(p[1]) + (p[1] > .86 ? 1 : -1) * RB * 2.9 * U) }
  }
  const at = b.mp.map((p, k) => mix(a.mp[k], p));
  if (eye?.mind && lit('wish')) drawWish(at[mind], mind, eye.mind);
  at.forEach((p, k) => b.on[k] && mallet(p, team(g.mode, k)));
  if (human && g.mode == 1 && state != 'menu') circle(at[0], RM * 1.12, '#ffb020', .018);                                    // 隊友也是藍色，黃圈的是自己
  if (eye && seats.filter(s => s.ai).length > 1 && (lit('path') || lit('ghost') || lit('wish'))) circle(at[mind], RM + .012, '#0d2746', .006, .7);             // 正在看誰的想法
  for (const r of rings) { r.t -= dt * 5; if (r.t > 0) circle(r.p, RB + (1 - r.t) * (.05 + .1 * r.s), '#6f8fb8', .006, r.t * r.s) } rings = rings.filter(r => r.t > 0);
  const drag = .96 ** (dt * 60); sparks = sparks.filter(s => (s[4] -= dt * 2.4) > 0); for (const s of sparks) { s[0] += s[2] * dt; s[1] += s[3] * dt; s[2] *= drag; s[3] *= drag; disc(s, .009 * Math.min(1, s[4] + .3), s[5], Math.min(1, s[4])) }
  if (flash > 0) { const hx = Hockey.halfX(g.mode); x.globalAlpha = flash * .22; x.fillStyle = flashColor; x.beginPath(); x.roundRect(X(-hx), Y(1), 2 * hx * U, 2 * U, Hockey.cornerR(g.mode) * U); x.fill(); x.globalAlpha = 1; flash -= dt * 2 }
}
