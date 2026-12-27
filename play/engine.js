// 桌上曲棍球：規則、AI 看到的畫面、神經網路，全部在瀏覽器裡算。
// 照 src/game.py、src/view.py、src/net.py 翻過來，函式名稱和順序都一樣；數字在 ai.js 的 RULES（自動匯出）。
// 改規則時要兩邊一起改，tests/test_web.py 會逐格比對。
'use strict';
const Hockey = (() => {
  const R = RULES, { NP, NB, FPS, SUB, HIST, RB, RM, H, FAR, SELF, ENT, BALL, BASE, ENT2, BALL2, DIM, VMAX } = R;
  let rand = Math.random;                                    // 測試時可以換掉
  const randf = (a, b) => a + (b - a) * rand(), randi = (a, b) => a + Math.floor((b - a) * rand());
  const randn = () => Math.sqrt(-2 * Math.log(1 - rand())) * Math.cos(2 * Math.PI * rand());
  const len = v => Math.hypot(v[0], v[1]), dot = (a, b) => a[0] * b[0] + a[1] * b[1], sgn = x => x < 0 ? -1 : 1;
  const add = (a, b, k = 1) => [a[0] + b[0] * k, a[1] + b[1] * k], mul = (a, k) => [a[0] * k, a[1] * k];
  const clamp = (x, a, b) => Math.min(Math.max(x, a), b), sum = a => a.reduce((p, q) => p + q, 0);

  // ==== 幾何 ====
  const goalHalf = m => m == 0 ? R.GOAL : m == 1 ? R.GOAL22 : R.GOAL4, ballsDue = m => m == 2 ? R.FFA_BALLS : 1;
  const halfX = m => m == 2 ? 1 : .5, cornerR = m => m == 2 ? .3 : .15;
  const seatRot = (m, s) => m == 0 ? 2 * s % 4 : m == 1 ? 2 * (s >> 1) : s, seatUsed = (m, s) => m != 0 || s < 2;
  const toEgo = (v, r) => r == 1 ? [v[1], -v[0]] : r == 2 ? [-v[0], -v[1]] : r == 3 ? [-v[1], v[0]] : [v[0], v[1]];
  const toWorld = (v, r) => r == 1 ? [-v[1], v[0]] : r == 2 ? [-v[0], -v[1]] : r == 3 ? [v[1], -v[0]] : [v[0], v[1]];
  function clampZone(p, mode) {
    const hx = halfX(mode), q = .70710678; let [x, y] = p;
    if (mode == 2) { const over = (y + Math.abs(x)) * q + RM; if (over > 0) { x -= sgn(x) * over * q; y -= over * q } }
    else y = Math.min(y, -RM);
    x = clamp(x, -hx + RM, hx - RM); y = Math.max(y, -1 + RM);
    if (mode == 2) y = Math.max(Math.min(y, -Math.abs(x) - 1.41421356 * RM), -1 + RM);
    const rc = cornerR(mode), cx = hx - rc, cy = -1 + rc;
    if (Math.abs(x) > cx && y < cy) {
      const d = [Math.abs(x) - cx, y - cy], L = len(d);
      if (L > rc - RM) { const k = (rc - RM) / L; x = sgn(x) * (cx + d[0] * k); y = cy + d[1] * k }
    }
    if (R.CREASE > 0) { const L = Math.hypot(x, y + 1), k = (R.CREASE + RM) / L; if (k > 1) { x *= k; y = -1 + (y + 1) * k } }
    return [x, y];
  }

  // ==== 物理 ====
  const softCap = v => { const s = len(v), a = R.VSOFT, b = R.VCAP; return s <= a ? v : mul(v, (a + (b - a) * Math.tanh((s - a) / (b - a))) / s) };
  function hitMallet(p, v, m, mv) {
    const d = add(p, m, -1), L = len(d);
    if (L < RB + RM) {
      const n = L > 1e-6 ? mul(d, 1 / L) : [0, 1], vn = dot(add(v, mv, -1), n);
      if (vn < 0) v = softCap(add(v, n, -(1 + R.E_MALLET) * vn));
      p = add(m, n, RB + RM);
    }
    return [p, v];
  }
  function hitBalls(pa, va, pb, vb) {
    const d = add(pa, pb, -1), L = len(d);
    if (L < 2 * RB) {
      const n = L > 1e-6 ? mul(d, 1 / L) : [1, 0], vn = dot(add(va, vb, -1), n);
      if (vn < 0) { va = softCap(add(va, n, -.95 * vn)); vb = softCap(add(vb, n, .95 * vn)) }
      pa = add(pa, n, RB - .5 * L); pb = add(pb, n, -(RB - .5 * L));
    }
    return [pa, va, pb, vb];
  }
  function hitWalls(p, v, mode, mask, gh) {
    let goal = -1;
    for (let r = 0; r < 4; r++) {
      const hd = mode != 2 && (r == 1 || r == 3) ? .5 : 1; let e = toEgo(p, r), u = toEgo(v, r);
      if (e[1] < -hd + RB) {
        if ((mask >> r & 1) && Math.abs(e[0]) < gh) {
          if (e[1] < -hd) goal = r;
          else {
            const post = [sgn(e[0]) * gh, -hd], d = add(e, post, -1), L = len(d);
            if (L < RB && L > 1e-6) {
              const n = mul(d, 1 / L), vn = dot(u, n);
              if (vn < 0) u = add(u, n, -(1 + R.E_WALL) * vn);
              p = toWorld(add(post, n, RB), r); v = toWorld(u, r);
            }
          }
        } else { if (u[1] < 0) u[1] *= -R.E_WALL; p = toWorld([e[0], -hd + RB], r); v = toWorld(u, r) }
      }
    }
    const rc = cornerR(mode), cx = halfX(mode) - rc, cy = 1 - rc;
    if (goal < 0 && Math.abs(p[0]) > cx && Math.abs(p[1]) > cy) {
      const c = [sgn(p[0]) * cx, sgn(p[1]) * cy], d = add(p, c, -1), L = len(d);
      if (L > rc - RB) { const n = mul(d, 1 / L), vn = dot(v, n); p = add(c, n, rc - RB); if (vn > 0) v = add(v, n, -(1 + R.E_WALL) * vn) }
    }
    return [p, v, goal];
  }
  function drive(v, cmd, h) { const dv = add(cmd, v, -1), L = len(dv), m = R.AMAX * h; return add(v, dv, L > m ? m / L : 1) }
  function zoneOf(p, mode) {
    if (mode != 2) return Math.abs(p[1]) < 1e-4 ? -1 : p[1] < 0 ? 0 : 2;
    let best = 0, low = 99; for (let r = 0; r < 4; r++) { const y = toEgo(p, r)[1]; if (y < low) { low = y; best = r } }
    return best;
  }
  const openGoals = (mode, on) => mode != 2 ? 5 : on[0] + 2 * on[1] + 4 * on[2] + 8 * on[3];
  const capped = (c, vm) => { const L = len(c); return L > vm ? mul(c, vm / L) : c };

  // ==== 一桌比賽 ====
  const pairs = n => Array.from({ length: n }, () => [0, 0]), fill = (n, x) => Array(n).fill(x);
  class Game {
    // win、lives：自訂比賽可以改先進幾球、幾條命；vw：每個座位看畫面的選項（1 = 推算時算隊友互推，2 = 隊友即時溝通，同 src/view.py）
    constructor(mode, { win = R.WIN_GOALS, lives = R.LIVES } = {}) {
      Object.assign(this, { mode, win, lives, fi: 0, goals: fill(4, 0), fouls: 0, dly: fill(4, 16), nk: fill(4, R.NK), vm: fill(4, VMAX), vw: fill(4, 0), hist: Array(HIST) });
      this.reset();
    }
    snap() {                                                 // 向量只會整個換掉、不會改內容，所以抄一層就夠
      const c = a => a.slice();
      return { bp: c(this.bp), bv: c(this.bv), bon: c(this.bon), hold: c(this.hold), mp: c(this.mp), mv: c(this.mv), cmd: c(this.cmd), on: c(this.on), lost: c(this.lost) };
    }
    reset() {
      const m = this.mode;
      Object.assign(this, { bp: pairs(NB), bv: pairs(NB), bon: fill(NB, 0), touch: fill(NB, -100000), side: fill(NB, -1), hold: fill(NB, 0), t: 0, age: 0, done: 0,
        mv: pairs(NP), mn: pairs(NP), cmd: pairs(NP), rew: fill(NP, 0), lost: fill(4, 0), on: m == 0 ? [1, 1, 0, 0] : [1, 1, 1, 1] });
      this.mp = this.on.map((o, k) => o ? toWorld(clampZone([m == 1 ? (k % 2 ? -.2 : .2) : 0, -.8], m), seatRot(m, k)) : [FAR, FAR]);
      for (let b = 0; b < ballsDue(m); b++) if (m == 2) this.serve(b, this.someone(-1)); else this.place(b, [randf(-.25, .25), 0]);
      const s = this.snap(); this.hist.fill(s);
    }
    place(b, p) { this.bp[b] = p; this.bv[b] = [0, 0]; this.bon[b] = 1; this.touch[b] = -100000; this.side[b] = zoneOf(p, this.mode); this.hold[b] = 0 }
    serve(b, toward) { this.place(b, toWorld([randf(-.2, .2), randf(-.6, -.5)], toward)) }
    someone(skip) {
      const k = randi(0, 4); if (this.mode != 2) return skip >= 0 ? 2 - skip : 2 * (k % 2);
      for (let i = 0; i < 4; i++) { const r = (k + i) % 4; if (this.on[r] == 1 && r != skip) return r }
      return k;
    }
    finish() {
      const { mode, lost, on } = this; this.done = 1;
      if (mode != 2) { const r = Math.sign(lost[2] - lost[0]); for (let k = 0; k < NP; k++) if (seatUsed(mode, k)) this.rew[k] = seatRot(mode, k) == 0 ? r : -r; return }
      const best = Math.min(...lost.filter((_, k) => on[k])), m = lost.filter((l, k) => on[k] && l == best).length;
      for (let k = 0; k < NP; k++) if (on[k]) this.rew[k] = lost[k] == best ? (1 - (m - 1) / 3) / m : -1 / 3;
    }
    score(b, g, scored) {
      this.bon[b] = 0; this.bp[b] = [0, 0]; this.bv[b] = [0, 0]; this.lost[g]++; if (scored) this.goals[g]++;
      if (this.mode != 2) { if (this.lost[g] >= this.win) this.finish(); return }
      if (this.lost[g] >= this.lives) {
        this.on = this.on.slice(); this.on[g] = 0; this.rew[g] = -1 / 3; this.mp[g] = [FAR, FAR]; this.mv[g] = [0, 0]; this.cmd[g] = [0, 0];
        if (sum(this.on) <= 1) this.finish();
      }
    }
    loserServes(b, g) { if (!this.done && sum(this.bon) < ballsDue(this.mode)) this.serve(b, this.mode == 2 && !this.on[g] ? this.someone(g) : g) }
    frame() {
      const s = this, { mode, bp, bv, bon, mp, mv } = s;
      for (let k = 0; k < NP; k++) s.mn[k] = [s.mn[k][0] * R.RHO + randn() * R.RHO_N, s.mn[k][1] * R.RHO + randn() * R.RHO_N];
      for (let sub = 0; sub < SUB; sub++) {
        const on = s.on, mask = openGoals(mode, on), old = mp.slice();
        for (let k = 0; k < NP; k++) if (on[k]) {
          const r = seatRot(mode, k), v = mv[k] = drive(mv[k], capped(s.cmd[k], s.vm[k]), H), real = add(v, s.mn[k], len(v) * s.nk[k]);
          mp[k] = toWorld(clampZone(toEgo(add(mp[k], real, H), r), mode), r);
        }
        if (mode == 1) for (let i = 0; i < 4; i += 2) {
          const d = add(mp[i], mp[i + 1], -1), L = len(d);
          if (L < 2 * RM) {
            const n = L > 1e-6 ? mul(d, 1 / L) : [1, 0], k = RM - .5 * L;
            mp[i] = toWorld(clampZone(toEgo(add(mp[i], n, k), i), mode), i); mp[i + 1] = toWorld(clampZone(toEgo(add(mp[i + 1], n, -k), i), mode), i);
          }
        }
        for (let a = 0; a < NB; a++) for (let b = 0; b < a; b++) if (bon[a] && bon[b]) [bp[a], bv[a], bp[b], bv[b]] = hitBalls(bp[a], bv[a], bp[b], bv[b]);
        for (let b = 0; b < NB; b++) if (bon[b] && !s.done) {
          let v = mul(bv[b], 1 - R.FRICTION * H), p = add(bp[b], v, H), g;
          for (let k = 0; k < NP; k++) if (on[k]) { const q = mp[k]; if (len(add(p, q, -1)) < RB + RM) { [p, v] = hitMallet(p, v, q, mul(add(q, old[k], -1), 1 / H)); s.touch[b] = s.t } }
          [p, v, g] = hitWalls(p, v, mode, mask, goalHalf(mode)); bp[b] = p; bv[b] = v;
          if (g >= 0) { s.score(b, g, true); s.loserServes(b, g) }
        }
      }
      s.t++; s.age++;
      const limit = Math.trunc(R.HOLD_S * FPS);
      for (let b = 0; b < NB; b++) if (bon[b] && !s.done) {
        const where = zoneOf(bp[b], mode);
        if (where != s.side[b]) { s.side[b] = where; s.hold[b] = 0; continue }
        s.hold[b]++;
        if (mode == 2 && !s.on[where]) s.hold[b] = Math.max(s.hold[b], Math.trunc((R.HOLD_S - R.DEAD_HOLD_S) * FPS) + 1);
        if (s.hold[b] >= limit) {
          s.fouls++;
          if (where >= 0 && mode >= R.HOLD_COST && (mode != 2 || s.on[where])) { s.score(b, where, false); s.loserServes(b, where) }
          else s.serve(b, s.someone(where));
        }
      }
      if (!s.done && sum(bon) < ballsDue(mode)) s.serve(bon.indexOf(0), s.someone(-1));
      if (!s.done && s.t >= Math.trunc(R.TIME_LIMIT_S * FPS)) s.finish();
    }
    advance(n = 1) { for (; n > 0; n--) { if (!this.done) this.frame(); this.fi = (this.fi + 1) % HIST; this.hist[this.fi] = this.snap() } }
    past(k) { return this.hist[(this.fi - k + 2 * HIST) % HIST] }                       // k 格以前的畫面

    // ==== 座位 k 看到的畫面。privileged = 看得到現在（只有評分網路用）====
    look(k, privileged = false) {
      const s = this, mode = s.mode, out = new Float32Array(DIM); if (!seatUsed(mode, k)) return out;
      const delay = privileged ? 0 : s.dly[k], f0 = s.past(delay), f1 = s.past(delay + 1), { on, lost } = f0; if (!on[k]) return out;
      const rot = seatRot(mode, k), mask = openGoals(mode, on), gh = goalHalf(mode), ego = v => toEgo(v, rot);
      const bp = f0.bp.slice(), bv = f0.bv.slice(), alive = f0.bon, gone = fill(NB, -1), m = f0.mp.slice(), mv = m.map((p, j) => mul(add(p, f1.mp[j], -1), FPS));
      let mine = f0.mv[k];
      const push = mode == 1 && (s.vw[k] & 1), talk = mode == 1 && (s.vw[k] & 2) && !privileged, pal = k ^ 1;      // pal：2 對 2 的隊友
      const skip = Math.max(delay - s.age, 0);
      for (let f = skip; f < delay; f++) {                   // 重新走到現在
        const c = capped(s.past(delay - 1 - f).cmd[k], s.vm[k]), q0 = talk && s.past(delay - f).mp[pal], q1 = talk && s.past(delay - 1 - f).mp[pal];
        for (let sub = 0; sub < SUB; sub++) {
          const old = m.slice();
          for (let j = 0; j < NP; j++) if (on[j]) {
            if (talk && j == pal) { m[j] = add(q0, add(q1, q0, -1), (sub + 1) / SUB); continue }       // 隊友說了自己真正在哪，不用猜
            const r = seatRot(mode, j); if (j == k) mine = drive(mine, c, H);
            m[j] = toWorld(clampZone(toEgo(add(m[j], j == k ? mine : mv[j], H), r), mode), r);
          }
          if (push) for (let i = 0; i < 4; i += 2) if (on[i] && on[i + 1]) {                             // 隊友互推；隊友的位置是真的，就只有自己讓
            const d = add(m[i], m[i + 1], -1), L = len(d); if (L >= 2 * RM) continue;
            const n = L > 1e-6 ? mul(d, 1 / L) : [1, 0], inside = (j, q) => { m[j] = toWorld(clampZone(toEgo(q, i), mode), i) };
            if (talk && i == 2 * (k >> 1)) inside(k, add(m[k], n, k == i ? 2 * RM - L : L - 2 * RM));
            else { inside(i, add(m[i], n, RM - .5 * L)); inside(i + 1, add(m[i + 1], n, .5 * L - RM)) }
          }
          for (let a = 0; a < NB; a++) for (let b = 0; b < a; b++) if (alive[a] && alive[b]) [bp[a], bv[a], bp[b], bv[b]] = hitBalls(bp[a], bv[a], bp[b], bv[b]);
          for (let b = 0; b < NB; b++) if (alive[b] && gone[b] < 0) {
            let v = mul(bv[b], 1 - R.FRICTION * H), p = add(bp[b], v, H);
            for (let j = 0; j < NP; j++) if (on[j] && len(add(p, m[j], -1)) < RB + RM) [p, v] = hitMallet(p, v, m[j], mul(add(m[j], old[j], -1), 1 / H));
            [bp[b], bv[b], gone[b]] = hitWalls(p, v, mode, mask, gh);
          }
        }
      }
      if (talk && on[pal]) mv[pal] = mul(add(s.past(0).mp[pal], s.past(1).mp[pal], -1), FPS);      // 隊友現在真正的速度
      // 自己
      const me = ego(m[k]), vme = ego(delay == 0 ? mv[k] : mine), cm = ego(s.cmd[k]), full = mode == 2 ? s.lives : s.win;
      out.set([me[0], me[1], vme[0], vme[1], cm[0] / VMAX, cm[1] / VMAX, s.dly[k] / 24, s.nk[k] * 4, s.vm[k] / VMAX]); out[9 + mode] = 1;
      out[12] = lost[rot] / full; out[13] = mode != 2 ? lost[2 - rot] / full : sum(on) / 4;
      out[14] = s.t / (R.TIME_LIMIT_S * FPS); out[15] = clamp((R.TIME_LIMIT_S - s.t / FPS) / 30, 0, 1); out[16] = sum(alive) / 3; out[17] = gh;
      if (privileged) { out[18] = s.mn[k][0]; out[19] = s.mn[k][1] }
      // 其他人
      for (let i = 0; i < 3; i++) {
        const j = mode == 1 ? k ^ (i + 1) : (k + 1 + i) % 4; if (!seatUsed(mode, j)) continue;
        const o = SELF + i * ENT, rj = (seatRot(mode, j) - rot + 4) % 4; out[rj > 0 ? o + 8 + rj : o + 1] = 1; out[o + 8] = lost[seatRot(mode, j)] / full;
        if (!on[j]) continue;
        const pj = ego(m[j]), vj = ego(mv[j]), o2 = BASE + i * ENT2; let q = ego(f0.mp[j]); out[o2] = q[0]; out[o2 + 1] = q[1];
        for (let h = 0; h < 3; h++) { const q2 = ego(s.past(delay + R.PAST * (h + 1)).mp[j]); out[o2 + 2 + 2 * h] = (q[0] - q2[0]) * FPS / R.PAST; out[o2 + 3 + 2 * h] = (q[1] - q2[1]) * FPS / R.PAST; q = q2 }
        out[o] = 1; out.set([pj[0] - me[0], pj[1] - me[1], pj[0], pj[1], vj[0], vj[1]], o + 2);
        if (talk && j == pal) { const cj = ego(s.cmd[j]); out[o + 12] = cj[0] / VMAX; out[o + 13] = cj[1] / VMAX }      // 隊友正要往哪動
        if (privileged) { const nj = ego(s.mn[j]); out.set([s.dly[j] / 24, s.nk[j] * 4, s.vm[j] / VMAX, nj[0], nj[1]], o + 12) }
      }
      // 球，和沒人碰的話接下來 1 秒
      const h = 1 / (FPS * R.FUT_SUB);
      for (let b = 0; b < NB; b++) if (alive[b]) {
        const o = SELF + 3 * ENT + b * BALL, o2 = BASE + 3 * ENT2 + b * BALL2, e2 = ego(f0.bp[b]); let p = bp[b], v = bv[b], g = gone[b], e = ego(p), u = ego(v), when = 0, nx = 0;
        out[o2] = e2[0]; out[o2 + 1] = e2[1];
        for (let i = 0; i < 3; i++) { const u2 = ego(s.past(delay + R.PAST * i).bv[b]); out[o2 + 2 + 2 * i] = u2[0]; out[o2 + 3 + 2 * i] = u2[1] }
        out.set([1, e[0], e[1], u[0], u[1], e[0] - me[0], e[1] - me[1]], o);
        if (zoneOf(p, mode) == zoneOf(f0.bp[b], mode)) out[o + 24] = (f0.hold[b] + delay - skip) / (R.HOLD_S * FPS);
        for (let f = 0; f < 60; f++) {
          for (let sub = 0; sub < R.FUT_SUB && g < 0; sub++) { v = mul(v, 1 - R.FRICTION * h); [p, v, g] = hitWalls(add(p, v, h), v, mode, mask, gh); when = f }
          if (nx < R.NPATH && f + 1 == R.PATH[nx]) { e = ego(p); out[o + 7 + 2 * nx] = e[0]; out[o + 8 + 2 * nx] = e[1]; nx++ }
        }
        if (g >= 0) { out[o + 19 + (g - rot + 4) % 4] = 1; out[o + 23] = 1 - when / 60 }
      }
      return out;
    }
  }

  // ==== 神經網路 ====
  class Net {
    constructor(d) {
      const raw = atob(d.data), all = new Float32Array(raw.length / 2); let at = 0; const take = n => all.subarray(at, at += n);
      for (let i = 0; i < all.length; i++) {                 // 半精度（16 位元）小數，檔案小一半
        const h = raw.charCodeAt(2 * i) | raw.charCodeAt(2 * i + 1) << 8, e = h >> 10 & 31, m = h & 1023;
        all[i] = (h >> 15 ? -1 : 1) * (e ? 2 ** (e - 15) * (1 + m / 1024) : 2 ** -24 * m);
      }
      this.L = d.size.map(([n, k]) => ({ n, k, w: take(k ? n * k : n), b: take(n) }));
    }
    run(i, x, act = true) {                                  // 一層：線性（或正規化）＋ SiLU
      const { n, k, w, b } = this.L[i], y = new Float32Array(n);
      if (k) for (let r = 0, j = 0; r < n; r++) { let a = b[r]; for (let c = 0; c < k; c++, j++) a += w[j] * x[c]; y[r] = a }
      else { let u = 0, q = 0; for (const v of x) u += v; u /= n; for (const v of x) q += (v - u) * (v - u); q = 1 / Math.sqrt(q / n + 1e-5); for (let r = 0; r < n; r++) y[r] = (x[r] - u) * q * w[r] + b[r] }
      if (act) for (let r = 0; r < n; r++) y[r] = y[r] / (1 + Math.exp(-y[r]));
      return y;
    }
    out(x) {
      const me = x.subarray(0, SELF), nb = this.L[1].n, ne = this.L[3].n, z = new Float32Array(SELF + 2 * nb + 2 * ne); z.set(me);
      const part = (n, count, size, from, first, avg, at) => {
        z.fill(-Infinity, at, at + n);
        for (let i = 0; i < count; i++) {
          const v = new Float32Array(size + SELF); v.set(x.subarray(from + i * size, from + (i + 1) * size)); v.set(me, size);
          if (!avg && !v[0]) { for (let r = 0; r < n; r++) z[at + r] = Math.max(z[at + r], 0); continue }       // 不在場上的球不算
          const y = this.run(first + 1, this.run(first, v));
          for (let r = 0; r < n; r++) { z[at + r] = Math.max(z[at + r], y[r]); z[at + n + r] += avg ? y[r] / count : y[r] }
        }
      };
      part(nb, NB, BALL, SELF + 3 * ENT, 0, false, SELF); part(ne, 3, ENT, SELF, 2, true, SELF + 2 * nb);
      const t = this.run(5, this.run(4, z, false)), q = this.run(7, this.run(6, t, false)); return this.run(8, q, false);
    }
  }
  const TABLE = [[0, 0]]; for (const s of R.SPEEDS) for (let i = 0; i < R.DIRS; i++) { const a = 2 * Math.PI * i / R.DIRS; TABLE.push([Math.cos(a) * s * VMAX, Math.sin(a) * s * VMAX]) }
  let vf = null;
  // 大師開球不拖時間。1 對 1：遮住比分（落後時會把球放著 5～7 秒），前 4 秒讓它以為剛拿到球；2 對 2：球停在自己這邊時，讓它以為 7 秒已經用掉 5 秒（不然每次都站 5 秒才打）
  const hurry = (mode, x) => {
    const b = SELF + 3 * ENT, mine = x[b + 2] < 0 && Math.hypot(x[b + 3], x[b + 4]) < .3;
    if (mode == 0) { x[12] = x[13] = 0; for (let i = 0; i < 3; i++) x[SELF + i * ENT + 8] = 0; if (mine && x[b + 24] < 4 / R.HOLD_S) x[b + 24] = Math.min(x[b + 24], .4 / R.HOLD_S) }
    if (mode == 1 && mine) x[b + 24] = Math.max(x[b + 24], 5 / R.HOLD_S);
    return x;
  };
  // pi：哪個 AI；x：看到的畫面 -> 自己視角的速度命令。temp = 出手的隨機程度，0 = 每次都選最想做的。score：每個選項的分數（給 wish 用）
  function decide(pi, x, temp = 1) { let best = 0, top = -Infinity; const o = pi.out(x); for (let i = 0; i < o.length; i++) { const v = temp > 0 ? o[i] / temp - Math.log(-Math.log(1 - rand())) : o[i]; if (v > top) { top = v; best = i } } return { cmd: TABLE[best], best, score: o } }
  const act = (pi, x, temp = 1) => decide(pi, x, temp).cmd;
  // 它想往哪動：每個方向（從自己的右邊開始逆時針）的機率，和停著不動的機率
  function wish(score) {
    const top = Math.max(...score), e = Array.from(score, v => Math.exp(v - top)), all = sum(e), dir = fill(R.DIRS, 0);
    for (let i = 1; i < e.length; i++) dir[(i - 1) % R.DIRS] += e[i] / all;
    return { dir, stay: e[0] / all };
  }
  function value(x) { vf = vf || new Net(VALUE.vf); const o = vf.out(x), top = Math.max(...o); let a = 0, n = 0; o.forEach((v, i) => { const p = Math.exp(v - top); n += p; a += p * (-R.VLIM + (i + .5) * 2 * R.VLIM / R.BINS) }); return a / n }

  // 沒人碰的話，球接下來會不會進：回傳 [進哪個球門（-1 = 沒進）, 幾秒後]
  function fly(g, b, secs = 1.5) {
    const mask = openGoals(g.mode, g.on), gh = goalHalf(g.mode), h = 1 / (FPS * R.FUT_SUB); let p = g.bp[b], v = g.bv[b], goal = -1;
    for (let t = 0; t < secs; t += h) { v = mul(v, 1 - R.FRICTION * h); [p, v, goal] = hitWalls(add(p, v, h), v, g.mode, mask, gh); if (goal >= 0) return [goal, t] }
    return [-1, secs];
  }

  // ==== 贏的機會（src/chance.py）====
  // 現在 a 比 b；下一球由 a 進的機會 p，之後每球 even；剩下的時間平均還會進 goals 球；先進 W 球贏
  function winChance(a, b, p, goals, W = R.WIN_GOALS, even = .5) {
    if (Math.max(a, b) >= W) return a > b ? 1 : 0;
    let st = new Map([[a * 100 + b, 1]]), total = 0, left = 1, pn = Math.exp(-goals), now = 0;
    for (let n = 0; n < 2 * W; n++) {
      const nx = new Map(), put = (k, q) => nx.set(k, (nx.get(k) || 0) + q), w = n ? even : p; now = 0;
      for (const [k, q] of st) { const x = Math.floor(k / 100), y = k % 100; now += q * (x > y ? 1 : x == y ? .5 : 0); if (Math.max(x, y) >= W) put(k, q); else { put(k + 100, q * w); put(k + 1, q * (1 - w)) } }
      total += pn * now; left -= pn; st = nx; pn *= goals / (n + 1);
    }
    return total + left * now;
  }
  // 藍方（座位 0）進下一球的機會（混戰沒有這個數字）
  const nextGoal = g => 1 / (1 + Math.exp(-VALUE.chance[g.mode].k * value(g.look(0, true))));
  // 藍方贏整場的機會，0～1；混戰是拿第一的機會。rate：平均每秒進幾球；even：之後每一球由藍方進的機會（不給就當作一樣強）
  function chance(g, { rate = VALUE.chance[g.mode].rate, even = .5, next = null } = {}) {
    const cal = VALUE.chance[g.mode]; if (g.mode != 2) return winChance(g.lost[2], g.lost[0], next ?? nextGoal(g), rate * (R.TIME_LIMIT_S - g.t / FPS), g.win, even);
    const s = [0, 1, 2, 3].map(k => g.on[k] ? cal.k * value(g.look(k, true)) + cal.life * (g.lives - g.lost[k]) : -Infinity), top = Math.max(...s), e = s.map(v => Math.exp(v - top)); return e[0] / sum(e);
  }
  return { Game, Net, act, decide, wish, hurry, value, chance, nextGoal, winChance, fly, toWorld, toEgo, seatRot, seatUsed, goalHalf, halfX, cornerR, setRandom: f => { rand = f } };
})();
