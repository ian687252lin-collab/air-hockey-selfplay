// 進球的慢動作重播：剪出關鍵的一段、補上兩格中間的畫面、控制快慢和鏡頭。
// 錄影每秒只有 60 格，放慢 5 倍以後一格要撐好幾張畫面，所以球、擊球器、鏡頭在兩格中間的位置都要補出來，不然會一頓一頓。
'use strict';
const SLOW = .2, LEAD = .6, TAIL = 14, AFTER = .9;             // 最慢時、出手以前各是原本的幾倍；尾巴拖幾格；進球後再看幾秒
const soft = t => { t = clamp(t, 0, 1); return t * t * (3 - 2 * t) }, blend = (p, q, t) => [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
const apart = (p, q) => Math.abs(p[0] - q[0]) + Math.abs(p[1] - q[1]) > .3;                                                   // 一格差這麼多：是重新開球，不是飛過去的
const dip = () => { cv.classList.remove('dip'); void cv.offsetWidth; cv.classList.add('dip') };                               // 切換時畫面暗一下再亮起來

// ==== 兩格中間 ====
function turn(a, b, j) {                                       // 這一格裡球 j 有沒有撞到東西（速度突然變）。有的話，把前後兩段直線接起來，算出在哪一刻（0～1）、哪裡轉彎
  const p = a.bp[j], q = b.bp[j], u = a.bv[j], v = b.bv[j], w = [u[0] - v[0], u[1] - v[1]], n = w[0] * w[0] + w[1] * w[1]; if (n < .09 || apart(p, q)) return null;
  const t = clamp((((q[0] - p[0]) * FPS - v[0]) * w[0] + ((q[1] - p[1]) * FPS - v[1]) * w[1]) / n, 0, 1), k = t / FPS, l = (1 - t) / FPS, c = [p[0] + u[0] * k, p[1] + u[1] * k], d = [q[0] - v[0] * l, q[1] - v[1] * l];
  return Math.hypot(c[0] - d[0], c[1] - d[1]) < .03 ? { t, p: blend(c, d, .5) } : { t: .5, p: blend(p, q, .5) };              // 接不起來（一格裡撞了兩次）：走直線
}
function ballAt(f, j, s) {                                     // 錄影 f 的第 s 格（可以有小數）：球 j 在哪裡、多快
  const i = clamp(Math.floor(s), 0, f.length - 2), t = clamp(s - i, 0, 1), a = f[i], b = f[i + 1], p = a.bp[j], q = b.bp[j]; if (apart(p, q)) return t < 1 ? [p, a.bv[j]] : [q, b.bv[j]];
  const c = turn(a, b, j); if (!c) return [blend(p, q, t), b.bv[j]];
  return t < c.t ? [blend(p, c.p, t / c.t), a.bv[j]] : [blend(c.p, q, (t - c.t) / Math.max(1e-6, 1 - c.t)), b.bv[j]];
}
function malletAt(f, k, s) {                                   // 擊球器：用前後四格畫一條平滑的曲線
  const n = f.length - 1, i = clamp(Math.floor(s), 0, n - 1), t = clamp(s - i, 0, 1), at = m => f[clamp(m, 0, n)].mp[k], p = at(i), q = at(i + 1); if (apart(p, q)) return p;
  const o = apart(at(i - 1), p) ? p : at(i - 1), r = apart(at(i + 2), q) ? q : at(i + 2);
  return [0, 1].map(d => p[d] + t / 2 * (q[d] - o[d] + t * (2 * o[d] - 5 * p[d] + 4 * q[d] - r[d] + t * (3 * (p[d] - q[d]) + r[d] - o[d]))));
}

// ==== 開始、結束 ====
function replay(after = () => { }) {
  if (!stats.tape) return after(); const { b, r = 0, color = '#ffffff' } = stats.tape; let { f } = stats.tape, n = f.length - 1, from = 0, tap = n, hits = [];
  const near = Array(NB).fill(-9);
  for (let i = 0; i + 1 < f.length; i++) for (let j = 0; j < NB; j++) {                                                       // 找出每一次碰撞；這顆球重新放上桌以前是上一球，剪掉
    const a = f[i], d = f[i + 1], hand = a.touch[j] != d.touch[j]; if (j == b && (!a.bon[j] || apart(a.bp[j], d.bp[j]))) { from = i + 1; tap = n; continue }
    if (j == b && hand) tap = i;
    const c = a.bon[j] && d.bon[j] && i - near[j] > 3 && turn(a, d, j); if (c) { near[j] = i; hits.push({ at: i + c.t, p: c.p, v: Math.hypot(...d.bv[j]), shot: hand, own: j == b }) }
  }
  let shot = n;                                                // 出手：最後一次打到球。進門前 8 格內才碰到的是沒擋住，18 格內連續碰到的算同一波，都再往前找；沒有人用力打，就從最後一次輕輕碰到算起
  for (const h of hits.filter(h => h.own && h.shot && h.at >= from).reverse()) { if (shot < n && (n - h.at > 60 || shot - h.at > 18 && n - shot > 8)) break; shot = h.at } if (shot == n) shot = tap;
  const start = Math.min(n, Math.max(from, Math.floor(Math.min(shot - 27, n - 42)))); f = f.slice(start); n -= start; shot = Math.max(0, shot - start);
  hits = hits.filter(h => h.at >= start).map(h => ({ ...h, at: h.at - start }));
  const z = f[n], y = f[Math.max(0, n - 1)], goal = mouth(r, z.bp[b], z.bv[b]), hx = Hockey.halfX(g.mode);                    // 錄影停在進球前一格：後面補 16 格，球走進球門，其他的慢慢停下來
  for (let i = 1; i <= 16; i++) {
    const k = 1.5 * (1 - Math.exp(-i / 1.5)), slide = (p, q, e) => { const c = [p[0] + q[0] * k, p[1] + q[1] * k], half = g.mode != 2 && e == RM ? Math.sign(p[1]) : 0; return [clamp(c[0], e - hx, hx - e), clamp(c[1], half > 0 ? e : e - 1, half < 0 ? -e : 1 - e)] };
    f.push({ ...z, bp: z.bp.map((p, j) => j == b ? blend(p, goal.p, i / goal.t) : z.bon[j] ? slide(p, z.bv[j].map(v => v / FPS), RB) : p), bv: z.bv.map((v, j) => j == b ? goal.v : v), mp: z.mp.map((p, k) => z.on[k] ? slide(p, [p[0] - y.mp[k][0], p[1] - y.mp[k][1]], RM) : p) });
  }
  const end = n + goal.t, zoom = CALM ? 1 : g.mode == 2 ? 2.1 : 1.75, big = Math.sqrt(12e6 / (cv.width * cv.height));          // 底圖最多 1200 萬點，手機才放得下
  const slow = clamp((end - shot) / FPS / 1.5, SLOW, 1);       // 出手到進門大約播 1.5 秒；慢慢滾進去的就不用放那麼慢
  clip = { f, b, r, color, goal, hits, shot, end, zoom, fine: Math.max(1, Math.min(zoom, big)), slow, lead: Math.max(LEAD, slow), sec: 0, after }; clip.way = plan(clip);
  clean(); dip(); say(''); $('#tape').hidden = false; $('#tape').classList.toggle('low', goal.p[1] > 0);                      // 字放在球門的另一頭，不要擋到球
}
function endClip() { if (!clip) return; const { after } = clip; clip = null; clean(); dip(); $('#tape').hidden = true; after() }

// ==== 快慢和鏡頭 ====
function pace(c, s) {                                          // 放到第 s 格時是原本的幾倍速：快出手時慢下來，球快進門時最慢；進門以後只剩尾巴，快一點收掉
  if (s > c.end) return SLOW + .3 * soft((s - c.end) / 4);
  const v = c.lead + (c.slow - c.lead) * soft((s - c.shot + 16) / 13); return v + (SLOW - v) * soft((s - c.end + 12) / 10);
}
function plan(c, late = 0, zoom = c.zoom) {                                   // 整段都知道了，所以先把鏡頭的路線算好：慢慢拉近、盡量少動，但球一直在畫面裡。每 1/60 秒一點：放到第 s 格、拉近 z 倍、對著 p
  const way = [], blur = (v, n) => { const at = k => v[clamp(k, 0, v.length - 1)]; let a = 0; for (let k = -n; k <= n; k++) a += at(k); return v.map((_, i) => { const m = a / (2 * n + 1); a += at(i + n + 1) - at(i - n); return m }) };      // 和前後 n 點平均
  for (let s = 0, left = AFTER; left > 0; s = Math.min(c.f.length - 1, s + pace(c, s))) { way.push({ s, p: [0, 0] }); if (s >= c.end) left -= 1 / 60 }
  const last = way.findIndex(q => q.s >= c.end); way.forEach((q, i) => { q.z = 1 + (zoom - 1) * soft((i / last - late) / (1 - late)) });      // 播到 late（0～1）才開始拉近，進門時拉到最近
  const ok = [Hockey.halfX(g.mode) + RIM, 1 + RIM].map((half, d) => {
    const tube = way.map(({ s, z }) => { const q = ballAt(c.f, c.b, Math.min(s, c.end))[0][d], e = half * (1 - 1 / z), r = half / z - .15; return [clamp(q - r, -e, e), clamp(q + r, -e, e), q] });          // 鏡頭可以待的範圍：不超出桌子，球離畫面邊至少 .15
    const keep = v => v.map((q, i) => clamp(q, tube[i][0], tube[i][1])); let v = keep(tube.map(t => t[2]));
    for (let i = 0; i < 60; i++) v = keep(blur(v, 10));
    return blur(blur(v, 8), 8).every((q, i) => { const { z, p } = way[i], e = half * (1 - 1 / z); p[d] = clamp(q, -e, e); return Math.abs(tube[i][2] - p[d]) < half / z - RB });
  });
  return zoom == 1 || ok[0] && ok[1] ? way : late < .7 ? plan(c, late + .15, zoom) : plan(c, 0, zoom > 1.2 ? 1 + (zoom - 1) * .65 : 1);      // 球太快、鏡頭跟不上：晚一點再拉近；還是不行就少拉近一點，重算一次
}

// ==== 一張畫面 ====
function playClip(dt) {
  const c = clip, { f, b, end, way } = c; c.sec += dt; const m = Math.min(way.length - 1.001, c.sec * 60), o = way[Math.floor(m)], q = way[Math.floor(m) + 1], h = m % 1, s = o.s + (q.s - o.s) * h;
  const i = Math.min(f.length - 2, Math.floor(s)), now = f[i], till = j => j == b ? Math.min(s, end) : s, balls = now.bp.map((_, j) => ballAt(f, j, till(j)));
  trail = balls.map((_, j) => {                                // 尾巴：過去 14 格走過的路，每格取三點，轉彎才不會被切掉一角
    let t = Math.max(0, s - TAIL); for (let k = i; k > t; k--) if (apart(f[k - 1].bp[j], f[k].bp[j])) { t = k; break }
    const out = []; for (; t < till(j); t += 1 / 3) out.push(ballAt(f, j, t)[0]); return out;
  });
  for (; c.hits.length && c.hits[0].at <= s; c.hits.shift()) { const { p, v, shot } = c.hits[0], k = Math.min(1, v / 5); if (k > .25) spark(p, k); if (shot) beep(130 + 170 * k, .2, .05 + .25 * k * k, 'triangle', 70); else beep(320, .07, .02 + .05 * k, 'sine', 180) }
  if (s >= end && !c.done) { c.done = true; cheer(c.r, c.color, c.goal); shake = 0; beep(190, .5, .3, 'triangle', 50) }
  const all = { ...now, bp: balls.map(a => a[0]), bv: balls.map(a => a[1]), mp: now.mp.map((_, k) => malletAt(f, k, s)), hold: [0, 0, 0], sunk: s >= end ? b : -1, left: 1 - soft((s - end) / 9) };
  render(all, all, 1, dt * .45, -1, { p: blend(o.p, q.p, h), z: o.z + (q.z - o.z) * h, fine: c.fine }); $('#tape i').style.width = Math.min(100, 6000 * c.sec / way.length) + '%'; if (c.sec * 60 >= way.length) endClip();
}
