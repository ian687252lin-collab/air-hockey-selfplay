// 流程和操作：選單、比賽怎麼開始和結束、記分板、聲音、滑鼠和觸控。
// 規則和 AI 在 engine.js，畫圖在 draw.js，慢動作重播在 replay.js，自訂比賽和實驗在 lab.js，測驗自己在 exam.js。
'use strict';
const saved = (k, d, ok = () => true) => { try { const v = JSON.parse(localStorage.getItem('hockey.' + k)); return v != null && ok(v) ? v : d } catch { return d } };        // 存的東西壞掉或看不懂（ok 說不行）時，用原本的設定
const keep = (k, v) => { try { localStorage.setItem('hockey.' + k, JSON.stringify(v)) } catch { } };
const el = (tag, text = '', cls = '') => { const e = document.createElement(tag); e.textContent = text; if (cls) e.className = cls; return e };
const wide = matchMedia('(min-width:1000px)'), flat = matchMedia('(max-width:999px) and (max-height:480px) and (orientation:landscape)');       // flat 和 style.css 蓋住球桌的條件一樣
const RULE_TEXT = ['先進 7 球贏。球在自己這邊最多 7 秒，超過就換對手開球。', '有黃圈的是你，隊友是 AI，先進 7 球贏。球在自己這邊滿 7 秒，算被進一球。', '每人 3 條命，兩顆球同時打，最後留下的贏。球在自己那區滿 7 秒也扣一條命。'];
const LEVEL_TEXT = { easy: '練得最少。反應和手都設成和人差不多。', mid: '練的量是新手的 5 倍。反應和手都設成和人差不多。', hard: '練的量是普通的 4 倍。反應和手都設成和人差不多。', best: '練的量是高手的 12 倍。反應和手都設成和人差不多。', sharp: '手完全不會歪、每秒想 30 次，人做不到。五種難度裡，最強的就是它。' };
const among = (...list) => v => list.includes(v), yes = among(true, false);
const set = { mode: saved('mode', 0, among(0, 1, 2)), level: saved('level', 'mid', v => LEVELS.some(l => l.id == v)), mins: saved('mins', TOUCH ? 3 : 7, among(2, 3, 5, 7)), react: null, ghost: saved('ghost', null, yes), path: saved('path', null, yes), wish: saved('wish', null, yes), sound: saved('sound', true, yes), replay: saved('replay', 'last', among('last', 'all', 'off')) };
// 「看 AI 在想什麼」的三個開關：沒動過的人（null）看 AI 自己打時，自動打開球路和想往哪動；測驗自己時一律關掉，才公平
const lit = k => match?.kind == 'exam' && state != 'menu' ? false : set[k] ?? (k != 'ghost' && !human && state != 'menu' && match?.kind != 'lab');
const level = id => LEVELS.find(l => l.id == id) || LEVELS[0];

// ==== 準備一場比賽 ====
// 一場：{ mode, seats: [{ me } 或 { ai, dly 反應幾格, nk 手歪多少, every 每幾格想一次, vm 最快速度的倍數 }], win, lives, mins, speed, kind }
const bodyOf = id => { const { dly, nk, every } = level(id); return { ai: id, dly, nk, every, vm: 1 } };
const quick = me => ({ mode: set.mode, win: WIN_GOALS, lives: LIVES, mins: set.mins, speed: 1, kind: 'quick',
  seats: Array.from({ length: set.mode ? 4 : 2 }, (_, k) => me && k == 0 ? { me } : { ...bodyOf(set.level), ...(set.react == null ? {} : { dly: set.react }) }) });
let state = 'menu', g, match, seats = [], human = false, ready = false, tick = 0, wait = 0, target = [0, -.8], before, film = [], clip = null, ending = 0, odds = .5, next = .5, stats, eye = 1;
const brains = {}, rot = k => Hockey.seatRot(g.mode, k);
const fetchJs = f => new Promise((ok, no) => { const s = document.createElement('script'); s.src = f + (document.documentElement.dataset.v || ''); s.onload = ok; s.onerror = () => { s.remove(); no() }; document.head.append(s) });      // data-v：公開版的代號，更新後才不會拿到存著的舊檔
const brainOf = id => brains[id] ||= fetchJs(`ai_${id}.js`).then(() => new Hockey.Net(AIS[id]), () => { delete brains[id]; throw Error('AI 載入失敗') });                                  // 每個難度的 AI 選到才載入
let judging; const loadJudge = () => { judging ||= VALUE.vf || fetchJs('ai_value.js').catch(() => { judging = null }) };                                                                    // 估「贏的機會」的網路和 AI 一樣大，等可以玩了再載入
async function load(m) { const nets = {}; for (const s of m.seats) if (s.ai) nets[s.ai] = await brainOf(s.ai); ready = true; loadJudge(); return nets }
const snap = () => ({ bp: g.bp.slice(), mp: g.mp.slice(), bv: g.bv.slice(), bon: g.bon.slice(), hold: g.hold.slice(), touch: g.touch.slice(), lost: g.lost.slice(), fouls: g.fouls, on: g.on.slice() });
function table(m, nets) {
  if (m.kind != 'lab') Lab.stop(); if (m.kind != 'exam') Exam.stop(); $('#tape').hidden = true; match = m; document.body.dataset.kind = m.kind; human = !!m.seats[0].me; seats = m.seats.map(s => ({ ...s, net: nets[s.ai], about: s.ai && level(s.ai) })); g = new Hockey.Game(m.mode, m);
  seats.forEach((s, k) => { g.dly[k] = s.me ? 0 : s.dly; g.nk[k] = s.me ? 0 : s.nk; g.vm[k] = VMAX * (s.vm ?? 1); g.vw[k] = s.me ? 0 : s.vw ?? s.about.vw });          // 人有自己的反應時間和手
  g.t = Math.round((TIME_LIMIT_S - m.mins * 60) * FPS); tick = wait = ending = 0; film = []; clip = null; odds = next = .5; target = g.mp[0].slice(); before = snap(); clean();
  stats = { from: g.t, fast: [0, 0, 0, 0], hits: [0, 0, 0, 0], aim: [0, 0, 0, 0], took: [0, 0, 0, 0], shot: [-99, -99, -99, -99], last: [-1, -1, -1], half: [0, 0], curve: [], goals: [], tape: null };
  if (!seats[eye]?.ai) eye = human ? 1 : 0; whose(); layout(); board();
}
function go(s) {
  state = s; document.body.dataset.state = s; $(['pause', 'over'].includes(s) && !wide.matches ? '#slot' : '#side').append($('#tools'));        // 手機沒有右邊那欄，暫停和打完時把開關搬進卡片裡
  const c = $('#cover'), tip = (s == 'play' || s == 'pause') && !human && match?.kind != 'lab' && !wide.matches && (lit('path') || lit('wish'));
  c.scrollTop = 0; delete $('#home').dataset.sure; $('#home').textContent = '回選單'; $('#redo').hidden = s != 'pause' || ['exam', 'lab'].includes(match?.kind); show(); trace();                                              // 卡片每次都從最上面開始看
  if (s == 'over' || s == 'card') { c.style.pointerEvents = 'none'; setTimeout(() => { c.style.pointerEvents = '' }, 400) }                         // 手指按一下跳過重播時，放開的那一下不要算成按卡片上的按鈕
  if ($('#hint').hidden == tip) { $('#hint').hidden = !tip; if (g) layout() }                                                                      // 手機看 AI 打：說明虛線和花瓣是什麼
}
// 手機的「上一頁」：不在首頁時多放一格紀錄，按下去是暫停或回首頁，在首頁再按才會離開遊戲
let leaving = false; const away = () => state != 'menu' || $('#menu').dataset.page != 'home';
function trace() { if (leaving) return; try { if (away() && !history.state?.in) history.pushState({ in: 1 }, ''); else if (!away() && history.state?.in) { leaving = true; history.back() } } catch { leaving = false } }
addEventListener('popstate', () => { if (leaving) { leaving = false; return trace() } if (!away()) return; if (state == 'play' || state == 'exam') pause(); else if (state == 'menu') page('home'); else $('#home').click(); trace() });
let order = 0;                                                 // 第幾次按。等 AI 載入時又按了別的，前一次就不算
async function start(m) {
  const me = ++order, b = document.activeElement?.closest?.('.go'), text = b?.textContent; let nets; unlock(); document.activeElement?.blur(); say('準備中');
  try { nets = await load(m) } catch { if (me == order) { say('AI 載入失敗', '檢查網路後再按一次'); if (b) b.textContent = '載入失敗，檢查網路後再按' } return }
  if (me != order) return;
  table(m, nets); go('play'); wait = human ? 3 * 40 : 20; if (!human) say('');
}
async function demo(again) {                                   // 選單後面自己打的那一場
  const m = quick(false); if (!again) { order++; say('') } const me = order; if (!g) table(m, {});                         // AI 還在載入時，先把球桌畫出來
  try { const nets = await load(m); if (me != order) return; table(m, nets); go('menu') } catch { $('#go').textContent = '載入失敗，檢查網路後再按' }
}

// ==== 每一格 ====
function think() {
  const now = seats.map((s, k) => s.net && g.on[k] && tick % s.every == 0);                // 大家先看，再一起動
  now.forEach((v, k) => { if (v) seats[k].view = g.look(k) });
  now.forEach((v, k) => { if (v) { const s = seats[k], a = s.about; s.mind = Hockey.decide(s.net, a.hurry ? Hockey.hurry(g.mode, s.view.slice()) : s.view, s.calm ?? a.calm ? 0 : 1); g.cmd[k] = Hockey.toWorld(s.mind.cmd, rot(k)) } });
}
let warm = false; const prime = () => { if (warm || !VALUE.vf) return; warm = true; Hockey.value(g.look(0, true)) };        // 「AI 估」第一次用要先準備一下（慢的手機要 0.05 秒），趁倒數、停頓或在選單時做，打球才不會頓
function judge() { if (!warm) return;                      // AI 估：下一球誰會進、整場誰會贏。把真人當成反應和手都普通的人；目前比數越懸殊，越相信會照這樣下去
  const d = g.dly[0], n = g.nk[0], a = g.lost[2], b = g.lost[0]; if (human) { g.dly[0] = 16; g.nk[0] = RULES.NK }
  if (g.mode == 2) odds = Hockey.chance(g);
  else { const even = (a + 10) / (a + b + 20), p = Hockey.nextGoal(g); next = p * even / (p * even + (1 - p) * (1 - even)); odds = Hockey.chance(g, { next, even, rate: (VALUE.chance[g.mode].rate * 45 + a + b) / (45 + (g.t - stats.from) / FPS) }) }
  g.dly[0] = d; g.nk[0] = n; stats.curve.push([g.t, odds]);
}
function reach([a, b]) {                                       // 自己那一區裡離 (a, b) 最近的點
  const hx = Hockey.halfX(g.mode) - RM, c = Math.SQRT2 * RM;
  if (g.mode == 2) { const over = (b + Math.abs(a) + c) / 2; if (over > 0) { const s = Math.max(0, Math.abs(a) - over); b = s ? b - over : -c; a = a < 0 ? -s : s } } else b = Math.min(b, -RM);
  return [clamp(a, -hx, hx), Math.max(b, -1 + RM)];
}
function follow() {                                            // 擊球器跟著滑鼠或手指
  const at = g.mp[0], aim = q => { const d = [q[0] - at[0], q[1] - at[1]], L = Math.hypot(...d), s = Math.min(L * FPS * .6, Math.sqrt(2 * AMAX * L) * .9, VMAX) / Math.max(L, 1e-6); return [d[0] * s, d[1] * s] };
  const c = aim(target), to = [at[0] + c[0] / 180, at[1] + c[1] / 180], ok = reach(to);
  g.cmd[0] = Math.hypot(ok[0] - to[0], ok[1] - to[1]) > 1e-6 ? aim(reach(target)) : c;      // 已經頂到中線或牆：不要再往外推，拉回來才不會慢半拍
}
const server = () => (g.bp[0][1] < 0 ? ['你', '你們'] : [' AI ', '對手'])[g.mode];                                          // 球在誰那邊，就是誰開球（混戰有兩顆球，不講）
const goal = () => { const q = stats.goals[stats.goals.length - 1]; return !!q && !q.foul && q.t == g.t };                  // 現在停下來是不是因為剛進球
function step() {
  if (wait > 0) {
    wait--; before = snap(); prime();
    if (wait == 8 && set.replay == 'all' && match.speed <= 1 && goal() && stats.tape && !stats.tape.seen && !g.done && !ending && state == 'play') {                // 每一球都重播：看完再說一次換誰開球，讓人回神
      stats.tape.seen = true; replay(() => { wait = 45; if (human) say(g.mode == 2 ? '繼續' : `換${server()}開球`, '', 700, true) });
    }
    if (human && tick == 0) { const n = Math.ceil(wait / 40); if (wait % 40 == 39 || wait == 0) { say(n ? String(n) : '', n && g.mode != 2 ? '球在中線上，先搶先打' : '', 0, g.mode != 2); beep(n ? 440 : 880, .12, .15) } } return;
  }
  if (g.done) return;
  think(); if (state == 'menu') prime(); else if (tick % (g.mode == 2 ? 60 : 12) == 6) judge();                                             // 和「想」錯開，手機才不會一格算太多
  if (human && g.on[0]) follow();
  before = snap(); film.push(before); if (film.length > 180) film.shift(); g.advance(1); tick++; events();
}
function events() {
  for (let b = 0; b < NB; b++) {
    if (!g.bon[b]) { trail[b] = []; stats.last[b] = -1; continue }
    const p = g.bp[b], v = Math.hypot(...g.bv[b]), jump = Math.hypot(p[0] - before.bp[b][0], p[1] - before.bp[b][1]) > .2; if (jump) trail[b] = [];
    trail[b].push(p); if (trail[b].length > 14) trail[b].shift(); if (g.mode != 2) stats.half[p[1] < 0 ? 0 : 1]++; if (jump) continue;
    const turn = Math.hypot(g.bv[b][0] - before.bv[b][0], g.bv[b][1] - before.bv[b][1]);
    if (g.touch[b] != before.touch[b] && turn > .3) {          // 有人打到球
      let k = 0, low = 9; g.mp.forEach((m, i) => { const d = g.on[i] ? Math.hypot(p[0] - m[0], p[1] - m[1]) : 9; if (d < low) { low = d; k = i } });
      hit(p, v, true); stats.last[b] = k; stats.fast[k] = Math.max(stats.fast[k], v); if (human && k == 0 && state == 'play') navigator.vibrate?.(8);
      if (g.t - stats.shot[k] > 12) { stats.shot[k] = g.t; stats.hits[k]++ }
      const [to] = v > 1 ? Hockey.fly(g, b) : [-1]; if (to >= 0 && to != rot(k) && g.t - (stats.aimed?.[k] ?? -99) > 12) { (stats.aimed ||= {})[k] = g.t; stats.aim[k]++ }       // 沒人碰就會進：射正
    } else if (turn > .5) hit(p, v * .6, false);
  }
  const foul = g.fouls > before.fouls, gone = g.lost.flatMap((l, r) => l > before.lost[r] ? [r] : []); gone.forEach(r => scored(r, foul));
  if (foul && !gone.length && state != 'menu') say(g.mode == 2 ? '重新開球' : '換人開球', g.mode == 2 ? '這一區已經沒有人' : '球停太久', 900);
  if (state == 'menu') { if (g.done) demo(true) } else if (!ending && (g.done || human && !g.on[0])) { ending = performance.now() + (gone.length ? 650 : match.kind == 'lab' ? 300 : 900); if (!gone.length && match.kind != 'lab') say('時間到') }
}
function scored(r, foul) {                                     // 球門 r 被進一球（或那一邊滿 7 秒）
  const m = g.mode, b = before.bon.findIndex((on, i) => on && (!g.bon[i] || Math.hypot(g.bp[i][0] - before.bp[i][0], g.bp[i][1] - before.bp[i][1]) > .2)), by = foul || b < 0 ? -1 : stats.last[b];
  const color = m == 2 ? by >= 0 && by != r ? by : r : r == 0 ? 1 : 0, mine = r == 0; wait = 45; stats.goals.push({ t: g.t, by: color, foul, b }); if (b >= 0) stats.last[b] = -1;
  if (by >= 0 && rot(by) != r) stats.took[by]++;
  if (!foul) cheer(r, COLOR[color], b < 0 ? null : { p: before.bp[b], v: before.bv[b] }); else flash = .6, flashColor = COLOR[color]; board();
  if (state == 'menu') return; if (!foul && b >= 0 && film.length > 1) stats.tape = { f: film.slice(), b, r, color: COLOR[color] };                // 留著給重播：最後一個進球
  if (human) navigator.vibrate?.(mine ? [30, 40, 30] : 40); chime(human && mine ? 'down' : 'up'); const who = [human ? '你' : '下面', '右邊', '上面', '左邊'][r];
  say(m == 2 ? `${who}少一條命` : human ? mine ? '被進球' : '進球！' : `${mine ? '紅' : '藍'}色進球`, foul ? '球停太久，滿 7 秒' : human && m != 2 && !g.done ? `換${server()}開球` : '', 750);
}

// ==== 比賽結束 ====
const clockOf = s => { const n = Math.round(s); return `${Math.floor(n / 60)} 分 ${n % 60} 秒` }, mine = () => human ? g.mode == 1 ? '你們' : '你' : '藍色';
function over() {
  if (state != 'play') return; const m = g.mode, r = g.rew[0], alive = g.on.reduce((a, b) => a + b, 0), s = (g.t - stats.from) / FPS; let t, u = '';
  if (match.kind == 'lab') return Lab.done(); if (match.kind == 'exam') return Exam.done();
  if (!human) { t = '打完了'; u = m == 2 ? g.rew.map((v, k) => g.on[k] && v > -.1 ? ['下面', '右邊', '上面', '左邊'][k] : '').filter(Boolean).join('、') + '第一' : `藍色 ${g.lost[2]} 比 ${g.lost[0]} 紅色` }
  else if (m == 2) {
    const best = g.rew.flatMap((v, k) => g.on[k] && v > -.1 ? [['你', '右邊', '上面', '左邊'][k]] : []).join('、');
    t = !g.on[0] ? `第 ${alive + 1} 名` : r > .9 ? '第一名！' : r > -.1 ? '並列第一' : `第 ${1 + g.lost.filter((l, k) => g.on[k] && l < g.lost[0]).length} 名`;
    u = !g.on[0] ? '命用完了' : g.t >= TIME_LIMIT_S * FPS ? `時間到，${best}剩最多命` : '撐到最後的就是你';
  } else { t = r > 0 ? `${mine()}贏了！` : r < 0 ? 'AI 贏了' : '平手'; u = `你${m ? '們' : ''} ${g.lost[2]} 比 ${g.lost[0]} AI` }
  const names = [...new Set(seats.filter((q, k) => q.ai && !(human && m == 1 && k == 1)).map(q => q.about.name))].join('、'), n = v => v.toFixed(1);
  const two = (f, fmt = String) => (m ? [[0, 1], [2, 3]] : [[0], [1]]).map(q => fmt(f(q))), add = a => q => q.reduce((z, k) => z + a[k], 0), top = a => q => Math.max(...q.map(k => a[k])), all = stats.half[0] + stats.half[1];
  $('#title').textContent = t; $('#sub').textContent = `${u}，${human ? '對手' : '上場的'}是${names}`; curve();
  facts(m == 2 ? [['', '你'].slice(0, human ? 2 : 1), ['打了多久', clockOf(s)], ...(human ? [['碰到球', `${stats.hits[0]} 次`], ['射門射正', `${stats.aim[0]} 次`], ['讓別人丟命', `${stats.took[0]} 次`], ['最快的一球', `每秒 ${n(stats.fast[0])} 公尺`]] : [])]
    : [[clockOf(s), human ? (m ? '你們' : '你') : '藍', human ? 'AI' : '紅'], ['射門射正', ...two(add(stats.aim))], ['碰到球', ...two(add(stats.hits))], ['最快（每秒幾公尺）', ...two(top(stats.fast), n)], ['球在這一邊的時間', ...stats.half.map(v => Math.round(100 * v / Math.max(1, all)) + '%')]]);
  $('#again').textContent = human ? '再打一場' : '再看一場'; $('#rerun').hidden = !stats.tape; go('over'); say(''); if (human) chime(r > 0 ? 'win' : 'end');
}
function facts(rows, head = true) {                            // head：第一列是標題
  $('#facts').replaceChildren(...rows.map((r, i) => { const tr = el('tr', '', i || !head ? '' : 'head'); r.forEach((c, j) => tr.append(el(j ? 'td' : 'th', c))); return tr }));
}
function curve() {                                             // 整場「贏的機會」的起伏，圓點是每一球
  const c = stats.curve, box = $('#curve'), W = 340, H = 92, a = stats.from, b = Math.max(g.t, a + 1), px = t => (6 + (W - 12) * (t - a) / (b - a)).toFixed(1), py = p => (6 + (H - 12) * (1 - p)).toFixed(1); box.hidden = c.length < 5; if (box.hidden) return;
  const at = t => { let i = 0; while (i < c.length - 1 && c[i + 1][0] <= t) i++; return c[i][1] }, end = g.mode == 2 ? (g.rew[0] > .9 ? 1 : 0) : (Math.sign(g.rew[0]) + 1) / 2, line = [...c.map(([t, p]) => `${px(t)},${py(p)}`), `${px(b)},${py(end)}`].join(' ');
  box.innerHTML = `<figcaption>${mine()}${g.mode == 2 ? '拿第一' : '贏'}的機會，AI 估的；圓點是${g.mode == 2 ? '有人丟命' : '進球'}</figcaption><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="贏的機會怎麼變"><path d="M6 ${H / 2}H${W - 6}" class="mid"/><polyline points="${line}"/>${stats.goals.map(q => `<circle cx="${px(q.t)}" cy="${py(at(q.t))}" r="4.5" fill="${COLOR[q.by]}"/>`).join('')}</svg>`;
}
function pause() { if (state == 'exam') return Exam.pause(); if (state != 'play') return; endClip(); if (state != 'play') return; $('#title').textContent = '暫停'; $('#sub').textContent = match.kind == 'lab' ? match.title : ''; facts([]); $('#curve').hidden = $('#rerun').hidden = true; $('#again').textContent = '繼續'; go('pause') }

// ==== 記分板 ====
const SEG = ['M3 0h14l-3 4H6z', 'M20 2v15l-2 2-2-2V6z', 'M20 23v15l-4-4V23l2-2z', 'M3 40h14l-3-4H6z', 'M0 23v15l4-4V23l-2-2z', 'M0 2v15l2 2 2-2V6z', 'M4 20l2-2h8l2 2-2 2H6z'], ON = ['012345', '12', '01643', '01623', '5612', '05623', '056423', '012', '0123456', '012356'];
const digit = n => SEG.map((d, i) => `<path d="${d}"${ON[n].includes(i) ? ' class="on"' : ''}/>`).join(''), led = (n, c) => `<span class="leds" style="color:${c}" role="img" aria-label="${n}">${[...String(n)].map(d => `<svg class="led" viewBox="0 0 20 40">${digit(+d)}</svg>`).join('')}</span>`;
function board() {
  $('#score').innerHTML = g.mode == 2 ? [0, 1, 2, 3].map(k => `<span class="life${g.on[k] ? '' : ' out'}"><span>${k ? ['', '右', '上', '左'][k] : human ? '你' : '下'}</span><i style="color:${COLOR[k]}">${Array.from({ length: g.lives }, (_, i) => `<b${i < g.lives - g.lost[k] ? ' class="on"' : ''}></b>`).join('')}</i></span>`).join('')
    : `<span class="who">${human ? (g.mode ? '你們' : '你') : '藍'}</span>${led(g.lost[2], COLOR[0])}<span class="colon"></span>${led(g.lost[0], COLOR[1])}<span class="who">${human ? 'AI' : '紅'}</span>`;
  if (match.kind == 'lab') Lab.tell();
}
let callEnd = 0; function say(t, sub = '', ms = 0, low = false) { const c = $('#call'); c.classList.toggle('low', low); c.textContent = t; if (sub) c.append(el('small', sub)); c.classList.toggle('show', !!t); callEnd = ms ? performance.now() + ms : 0 }
let clockText = '', oddsText = '', mindText = '', mindAt = 0; const WAYS = ['右', '右上', '上', '左上', '左', '左下', '下', '右下'];
function texts(now) {
  const sec = Math.max(0, Math.ceil(TIME_LIMIT_S - g.t / FPS)), t = `${Math.floor(sec / 60)}:${String(sec % 60).padStart(2, '0')}`; if (t != clockText) { $('#clock').textContent = clockText = t; $('#clock').classList.toggle('low', sec <= 15) }
  const me = mine(), pc = v => Math.round(v * 100) + '%', o = !warm ? '' : g.mode == 2 ? `AI 估${me}拿第一的機會 ${pc(odds)}` : `AI 估：下一球${me}進 ${pc(next)}，整場${me}贏 ${pc(odds)}`; if (o != oddsText) { $('#odds span').textContent = oddsText = o; $('#odds i').style.width = odds * 100 + '%' }
  if (callEnd && now > callEnd) say('');
  const s = seats[eye]; if (now > mindAt && s?.mind && wide.matches) {                  // 右邊那欄：它現在最想做什麼
    mindAt = now + 250; const w = s.mind.wish ||= Hockey.wish(s.mind.score), i = w.dir.indexOf(Math.max(...w.dir)), three = [-1, 0, 1].reduce((a, j) => a + w.dir[(i + j + DIRS) % DIRS], 0), way = WAYS[Math.round((i / DIRS * 4 + rot(eye)) * 2) % 8];
    const text = !g.on[eye] ? '出局了' : w.stay > three ? `停著不動（${pc(w.stay)}）` : `往${way}動（${pc(three)}）`; if (text != mindText) $('#mind').textContent = mindText = text;
  }
}

// ==== 聲音（程式合成，不用下載）====
let A = null; function unlock() { try { A = A || new (window.AudioContext || window.webkitAudioContext)(); A.resume?.() } catch { } }
function beep(f, d, v, type = 'sine', to = f) { if (!A || !set.sound || state == 'menu') return; const o = A.createOscillator(), q = A.createGain(), t = A.currentTime; o.type = type; o.frequency.setValueAtTime(f, t); o.frequency.exponentialRampToValueAtTime(to, t + d); q.gain.setValueAtTime(v, t); q.gain.exponentialRampToValueAtTime(.001, t + d); o.connect(q).connect(A.destination); o.start(); o.stop(t + d) }
const chime = k => ({ up: [523, 784], down: [330, 220], win: [523, 659, 784, 1047], end: [392, 330] })[k].forEach((f, i) => setTimeout(beep, i * 120, f, .3, .2));
let lastHit = 0; function hit(p, v, mallet) { const n = performance.now(), s = Math.min(1, v / 5); if (n - lastHit > 45 && (match.speed <= 1 || Math.random() < .3)) { lastHit = n; if (mallet) beep(260 + 420 * s, .07, .06 + .3 * s * s, 'triangle', 160); else beep(900, .03, .03 + .08 * s, 'square', 500) } if (s > .25 && match.speed <= 2) spark(p, s) }

// ==== 主迴圈 ====
let last = 0, acc = 0;
function loop(now) {
  requestAnimationFrame(loop); if (!g) return; const dt = Math.min(.1, Math.max(0, now - last) / 1000); last = now; if ((state == 'play' || state == 'exam') && flat.matches) pause();
  if (state == 'exam') return Exam.frame(now, dt); if (clip) return playClip(dt);
  if (state == 'play' || state == 'menu') {
    const sp = wait ? Math.max(1, match.speed) : match.speed, from = performance.now();        // 慢動作只放慢打球，倒數和進球後的停頓照正常速度
    acc += dt * FPS * sp; let n = 0; while (acc >= 1 && n < 6 * Math.max(1, sp) && performance.now() - from < 14 && !clip) { step(); acc--; n++ } if (acc > 1) acc = 0;
    if (ending && now > ending) { ending = 0; if (state == 'play') set.replay != 'off' && match.speed <= 1 && match.kind != 'exam' && goal() ? replay(over) : over() }
  }
  render(before, g, Math.min(1, acc), dt, state == 'menu' && !wide.matches ? -1 : eye); texts(now);
}

// ==== 操作 ====
const place = (e, up = 0) => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left - cx) / U, -(e.clientY - up - r.top - cy) / U] };
const lift = e => e.pointerType == 'mouse' ? 0 : Math.min(46, RM * U + 28);                                                // 用手指時，擊球器在手指上面一點，才看得到
let fingers = [];                                              // 按著的手指，照先後；只跟最後按下去的那一根，不然兩根手指會把擊球器拉來拉去
addEventListener('pointerdown', e => { tabbed = false; if (e.pointerType != 'mouse') fingers = [...fingers.filter(i => i != e.pointerId), e.pointerId] }, true);
for (const n of ['pointerup', 'pointercancel']) addEventListener(n, e => { fingers = fingers.filter(i => i != e.pointerId) }, true);
for (const n of ['pointerdown', 'pointermove']) addEventListener(n, e => {      // 滑鼠跑到旁邊的選單上也繼續跟
  if (state == 'exam') return Exam.point(e, n == 'pointerdown');
  if (clip && n == 'pointerdown' && !e.target.closest('button')) return endClip();
  if (state != 'play' || !human) return;
  if (e.pointerType != 'mouse') { if (!e.target.closest('#stage') || e.target.closest('button')) return; e.preventDefault(); if (fingers.length && e.pointerId != fingers[fingers.length - 1]) return }
  target = place(e, lift(e));
});
document.addEventListener('touchmove', e => { if ((state == 'play' || state == 'exam') && e.target.closest?.('#stage')) e.preventDefault() }, { passive: false });
let tabbed = false;                                            // 用 Tab 鍵選到按鈕時，空白鍵留給那個按鈕
addEventListener('keydown', e => {
  const k = e.key.toLowerCase(); if (k == 'tab') tabbed = true; if (e.repeat || e.ctrlKey || e.metaKey || e.altKey) return;
  const way = { arrowright: 1, arrowdown: 1, arrowleft: -1, arrowup: -1 }[k], one = e.target.closest?.('[role=radio]'); if (way && one) { const all = [...one.parentElement.children], b = all[(all.indexOf(one) + way + all.length) % all.length]; e.preventDefault(); b.click(); return b.focus() }        // 選項用方向鍵換
  if (clip && [' ', 'enter', 'escape'].includes(k)) { e.preventDefault(); return endClip() }
  const on = state == 'play' || state == 'exam';
  if (k == ' ' && (on || (state == 'pause' || state == 'card') && !(tabbed && e.target.closest?.('button,input')))) { e.preventDefault(); document.activeElement?.blur(); on ? pause() : $('#again').click() }
  if (k == 'escape' && on) pause(); if (k == 'r' && (state == 'play' || state == 'pause' || state == 'over') && match.kind != 'exam') rematch();
  const box = { g: '#ghost', p: '#path', d: '#wish' }[k]; if (box) $(box).click();
});
document.addEventListener('visibilitychange', () => { if (document.hidden) pause() }); addEventListener('blur', () => { if (human) pause() });
addEventListener('resize', () => g && layout()); wide.addEventListener('change', () => { go(state); layout() });

// ==== 選單 ====
const buttons = (box, list, name = 'v') => { box.replaceChildren(...list.map(([v, text, small]) => { const b = el('button', text); b.dataset[name] = v; b.setAttribute('role', 'radio'); if (small) b.append(el('small', small)); return b })) };
const mark = (box, v) => { for (const b of box.children) b.setAttribute('aria-checked', b.dataset.v == String(v)) };
const radios = (box, f) => box.addEventListener('click', e => { const b = e.target.closest('button'); if (b) f(isNaN(b.dataset.v) ? b.dataset.v : +b.dataset.v) });
function page(name) { for (const p of document.querySelectorAll('.page')) p.hidden = p.id != 'p-' + name; $('#menu').scrollTop = 0; $('#menu').dataset.page = name; trace(); if (name == 'lab') Lab.show(); if (name == 'custom') Custom.show(); if (name == 'exam') Exam.show() }
function whose() {                                             // 看誰的想法：場上有好幾個 AI 時可以換
  const list = seats.flatMap((s, k) => s.ai ? [k] : []), name = k => g.mode == 2 ? ['下面', '右邊', '上面', '左邊'][k] : g.mode == 1 ? (human && k == 1 ? '隊友' : ['藍 1', '藍 2', '紅 1', '紅 2'][k]) : k ? '紅色' : '藍色';
  $('#who').hidden = list.length < 2; $('#who').replaceChildren(...list.map(k => { const b = el('button', name(k)); b.dataset.v = k; b.setAttribute('role', 'radio'); b.style.setProperty('--c', COLOR[team(g.mode, k)]); b.setAttribute('aria-checked', k == eye); return b }));
  const s = seats[eye], q = match.kind == 'quick' && s?.ai; $('#slide').hidden = !q; $('#body').textContent = s?.ai ? `${s.about.name}：看到的是 ${(s.dly / FPS).toFixed(2)} 秒前的畫面，手${s.nk ? '會歪' : '不會歪'}，每秒想 ${FPS / s.every} 次${g.mode == 1 && g.vw[eye] & 2 ? '，會和隊友溝通' : ''}` : ''; mindText = '';
}
function show() {
  mark($('#modes'), set.mode); mark($('#levels'), set.level); mark($('#mins'), set.mins); mark($('#replay'), set.replay); $('#lnote').textContent = set.react == null ? LEVEL_TEXT[set.level] : `你把它的反應改成 ${(set.react / FPS).toFixed(2)} 秒了。再按一次「${level(set.level).name}」就還原。`;
  const other = state != 'menu' && match?.kind == 'quick' && (match.mode != set.mode || match.mins != set.mins || seats.some(s => s.ai && s.ai != set.level)); $('#go').textContent = !ready ? '載入中…' : other ? '換成這樣，重新開始' : '開始比賽';
  $('#rule').textContent = (TOUCH ? '手指按住球桌拖動，' : '移動滑鼠，') + '藍色的就跟著走。' + RULE_TEXT[set.mode]; $('#sound').checked = set.sound; for (const k of ['ghost', 'path', 'wish']) { $('#' + k).checked = lit(k); $('#' + k).disabled = match?.kind == 'exam' && state != 'menu' } $('#seen').textContent = human || state == 'menu' ? '你' : '對手';
  const v = set.react ?? level(set.level).dly, s = v / FPS, [low, high] = level(set.level).knows.dly; $('#react').value = v; $('#rv').textContent = s.toFixed(2) + ' 秒'; $('#rnote').textContent = v < low || v > high ? `「${level(set.level).name}」沒練過這樣的反應，可能會打得怪怪的` : (s < .1 ? '比任何人都快' : s < .2 ? '比一般人快' : s < .3 ? '和人差不多' : s < .4 ? '比人「看到就按」慢' : s < .55 ? '和人「看清是哪一個再按」差不多' : '比一般人慢') + (v == level(set.level).dly ? '，原本的設定' : '');
}
const pick = (key, again) => v => { set[key] = v; keep(key, v); if (key == 'level') set.react = null; show(); if (again && state == 'menu') demo() };
buttons($('#levels'), LEVELS.map(l => [l.id, l.name, l.sub])); buttons($('#mins'), [2, 3, 5, 7].map(n => [n, String(n)])); buttons($('#replay'), [['last', '最後一球'], ['all', '每一球'], ['off', '不播']]);
radios($('#modes'), pick('mode', true)); radios($('#levels'), pick('level', true)); radios($('#mins'), pick('mins', true)); radios($('#replay'), pick('replay')); radios($('#who'), v => { eye = v; whose() });
$('#go').onclick = () => start(quick(true)); $('#watch').onclick = () => start(quick(false)); $('#pause').onclick = $('#pause').onpointerdown = pause; $('#home').onclick = () => {                                   // 測驗做到一半：先問一次
  const b = $('#home'); if (match?.kind == 'exam' && Exam.busy && !b.dataset.sure) { b.dataset.sure = 1; b.textContent = '真的要離開？要從頭再測一次'; return }
  say(''); Lab.stop(); set.react = null; demo();
};
$('#redo').onclick = () => rematch(); const rematch = () => start(match.kind == 'quick' ? quick(human) : match);                                                    // 打完換了難度或玩法，再打一場就用新的
$('#again').onclick = () => { if (state == 'pause') { unlock(); go('play'); last = performance.now(); if (human && tick && !goal()) { wait = Math.max(wait, 45); say('繼續', '', 500, true) } } else if (state == 'card') Exam.next(); else rematch() };
$('#rerun').onclick = () => { state = document.body.dataset.state = 'play'; replay(() => go('over')) };
for (const b of document.querySelectorAll('[data-page]')) b.addEventListener('click', () => { if (b.tagName == 'BUTTON') page(b.dataset.page) });
for (const k of ['ghost', 'path', 'wish', 'sound']) $('#' + k).onchange = e => { set[k] = e.target.checked; keep(k, set[k]) };
$('#react').oninput = e => { set.react = +e.target.value; show(); if (match?.kind == 'quick') { seats.forEach((s, k) => { if (s.ai) s.dly = g.dly[k] = set.react }); match.seats.forEach(s => { if (s.ai) s.dly = set.react }); whose() } };
