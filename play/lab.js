// 自訂比賽（每個位置選 AI 和身體）和重現實驗（量過的數字，現場打給你看）。
'use strict';
const SEAT_NAMES = [['藍色（下面）', '紅色（上面）'], ['藍 1（下面）', '藍 2（下面）', '紅 1（上面）', '紅 2（上面）'], ['藍色（下面）', '紅色（右邊）', '黃色（上面）', '紫色（左邊）']];
const sec = f => (f / FPS).toFixed(2) + ' 秒', shaky = v => v == 0 ? '完全不歪' : v < .2 ? '比人準' : v < .36 ? '和人差不多' : '比人歪';
const bodyText = s => `反應 ${sec(s.dly)}・手${s.nk ? shaky(s.nk) : '不歪'}・每秒想 ${FPS / s.every} 次${(s.vm ?? 1) != 1 ? `・速度 ${Math.round(s.vm * 100)}%` : ''}`, talks = s => s.vw ?? level(s.ai).vw;       // talks：2 對 2 會不會和隊友溝通
function slider(label, min, max, by, value, fmt, on) {
  const box = el('label', '', 'slide'), out = el('output', fmt(value)), i = document.createElement('input'); Object.assign(i, { type: 'range', min, max, step: by, value });
  const say = () => { out.textContent = fmt(+i.value); i.setAttribute('aria-valuetext', out.textContent) }; say(); i.setAttribute('aria-label', label); i.oninput = () => { say(); on(+i.value) }; box.append(el('span', label), out, i); return box;
}
function choice(label, list, value, on) {
  const box = el('div', '', 'field'), s = el('div', '', 'seg'); s.setAttribute('role', 'radiogroup'); s.setAttribute('aria-label', label);
  buttons(s, list); mark(s, value); radios(s, v => { mark(s, v); on(v) }); box.append(el('span', label, 'label'), s); return box;
}

// ==== 自訂比賽 ====
const Custom = (() => {
  const fine = v => SEAT_NAMES[v.mode] && v.seats.length == 4 && v.seats.every((s, k) => s.me ? !k : LEVELS.some(l => l.id == s.ai) && [s.dly, s.nk, s.vm].every(Number.isFinite) && [1, 2, 4, 8].includes(s.every)) && [v.win, v.lives, v.mins, v.speed].every(n => n > 0);
  const c = { mode: 0, win: WIN_GOALS, lives: LIVES, mins: 3, speed: 1, seats: [{ me: true }, bodyOf('mid'), bodyOf('mid'), bodyOf('mid')], ...saved('custom', {}, fine) };
  let open = 1, mine = null, from = '';                        // 哪一個位置是打開的；從實驗帶過來時，自己原本的設定先收著、寫明是哪個實驗
  const save = () => keep('custom', mine || c), copy = v => JSON.parse(JSON.stringify(v)), count = () => c.mode ? 4 : 2, solo = () => c.seats.slice(0, count()).every(s => s.ai);
  function odd(s) {                                            // 超出這個 AI 練習過的範圍
    const k = level(s.ai).knows, out = [], bad = (v, [a, b]) => v < a - 1e-6 || v > b + 1e-6;
    if (bad(s.dly, k.dly)) out.push('反應'); if (bad(s.nk, k.nk)) out.push('手'); if (s.every != level(s.ai).every) out.push('每秒想幾次'); if (bad(s.vm, k.vm)) out.push('速度');
    return out.length ? `它練習時沒遇過這樣的設定（${out.join('、')}），可能會打得怪怪的` : '';
  }
  function seat(k) {
    const s = c.seats[k], box = el('details', '', 'seat'), head = el('summary'), dot = el('i'), who = el('b', SEAT_NAMES[c.mode][k]), info = el('span'), body = el('div', '', 'knobs'), alarm = el('p', '', 'alarm');
    dot.style.background = COLOR[team(c.mode, k)]; box.open = open == k; box.ontoggle = () => { if (!box.open) return; open = k; for (const d of $('#c-seats').children) if (d != box) d.open = false; requestAnimationFrame(() => head.scrollIntoView({ block: 'nearest' })) };      // 上面那格收起來時，剛點的這格不要跑出畫面
    const write = () => { info.textContent = s.me ? '你' : `${level(s.ai).name}・${bodyText(s)}${c.mode == 1 && talks(s) ? '・會溝通' : ''}`; alarm.textContent = s.me ? '' : odd(s); save() };
    const swap = v => { if (v == 'me') c.seats[k] = { me: true }; else c.seats[k] = bodyOf(v); open = k; show() };
    body.append(choice('誰來打', [...(k ? [] : [['me', '你']]), ...LEVELS.map(l => [l.id, l.name])], s.me ? 'me' : s.ai, swap));
    if (!s.me) body.append(slider('反應時間', 0, 36, 1, s.dly, sec, v => { s.dly = v; write() }), slider('手會歪多少', 0, .56, .07, s.nk, v => `${Math.round(v / .28 * 100)}%（${shaky(v)}）`, v => { s.nk = v; write() }),
      choice('每秒想幾次', [[8, '7.5'], [4, '15'], [2, '30'], [1, '60']], s.every, v => { s.every = v; write() }), ...(c.mode == 1 ? [choice('和隊友溝通（隊友直接告訴它自己在哪、要往哪動）', [[0, '不會'], [3, '會']], talks(s) ? 3 : 0, v => { s.vw = v; write() })] : []), slider('最快的手速', .5, 1.2, .1, s.vm, v => Math.round(v * 100) + '%', v => { s.vm = v; write() }), alarm);
    head.append(dot, who, info); box.append(head, body); write(); return box;
  }
  function show() {
    $('#c-note').textContent = mine ? `這是「${from}」的設定，改好以後按下面的按鈕看它們打。想自己上場，就把藍色的「誰來打」換成「你」。` : '每個位置都可以換 AI，也可以改它的反應、手和速度。'; mark($('#c-modes'), c.mode); $('#c-seats').replaceChildren(...Array.from({ length: count() }, (_, k) => seat(k)));
    if (!solo() && c.speed > 1 || solo() && c.speed == .75) c.speed = 1;
    $('#c-match').replaceChildren(c.mode == 2 ? slider('每人幾條命', 1, 9, 1, c.lives, v => v + ' 條', v => { c.lives = v; save() }) : slider('先進幾球贏', 1, 15, 1, c.win, v => v + ' 球', v => { c.win = v; save() }), slider('一場最多', 1, 7, 1, c.mins, v => v + ' 分鐘', v => { c.mins = v; save() }),
      choice(solo() ? '播放速度' : '遊戲快慢（放慢時你和 AI 都變慢，等於你多了時間想）', [[.25, '¼'], [.5, '½'], ...(solo() ? [[1, '正常'], [2, '2 倍'], [4, '4 倍'], [8, '8 倍']] : [[.75, '¾'], [1, '正常']])], c.speed, v => { c.speed = v; save() }));
    $('#c-go').textContent = solo() ? '開始看' : '開始比賽'; save();
  }
  buttons($('#c-modes'), [[0, '1 對 1'], [1, '2 對 2'], [2, '4 人混戰']]); radios($('#c-modes'), v => { c.mode = v; open = 1; show() });
  $('#c-go').onclick = () => start({ mode: c.mode, win: c.win, lives: c.lives, mins: c.mins, speed: c.speed, seats: c.seats.slice(0, count()).map(s => ({ ...s })), kind: 'custom' });
  return { show() { if (mine) { Object.assign(c, mine); mine = null; open = 1 } show() },                                        // 從首頁進來：用自己原本的設定
    use(m) { page('custom'); mine = copy(c); from = m.title; open = 0; Object.assign(c, { mode: m.mode, seats: [...m.seats.map(s => ({ vm: 1, ...s })), bodyOf('mid'), bodyOf('mid')].slice(0, 4) }); show() } };
})();

// ==== 重現實驗 ====
const Lab = (() => {
  let now = null, speed = 4;                                   // now：正在重現的實驗和累計的結果
  const side = s => ({ vm: 1, ...bodyOf(s.ai), ...s }), seatsOf = e => e.mode ? [e.blue, e.blue, e.red, e.red].map(side) : [side(e.blue), side(e.red)];
  function show() {
    $('#l-list').replaceChildren(...LAB.map(e => {
      const c = el('article', '', 'test'), vs = el('p', '', 'vs'), go = el('button', '開始看', 'small'), tune = el('button', '自己調', 'text');
      for (const [s, k] of [[e.blue, 0], [e.red, 1]]) { const b = el('b', s.say); b.style.color = COLOR[k]; vs.append(b, k ? '' : ' 對 ') }
      go.onclick = () => run(e); tune.onclick = () => Custom.use({ title: e.title, mode: e.mode, seats: seatsOf(e) }); const foot = el('div', '', 'foot'); foot.append(go, tune);
      c.append(el('h3', e.title), vs, el('p', e.why, 'note'), el('p', `量到：每 10 球，藍色進 ${e.share.toFixed(1)} 球（打 ${e.games.toLocaleString()} 場）`, 'said'), foot); return c;
    }));
  }
  const run = e => { now = { e, a: 0, b: 0, n: 0 }; mark($('#l-speed'), speed); again() }, name = (k, s, n) => { const b = el('b', `${'藍紅'[k]}：${s.say}`); b.style.color = COLOR[k]; return [b, el('span', `　${n} 球`, 'n')] };
  function again() { const e = now.e; start({ mode: e.mode, seats: seatsOf(e), win: WIN_GOALS, lives: LIVES, mins: TIME_LIMIT_S / 60, speed, kind: 'lab', title: e.title }).then(() => { if (!now || match.kind != 'lab') return; $('#strip').hidden = false; tell(); layout() }) }
  function tell() {
    if (!now || match.kind != 'lab') return; const a = now.a + g.lost[2], b = now.b + g.lost[0];
    const n = now.e.games.toLocaleString(), want = now.e.share.toFixed(1), part = (...c) => { const s = el('span', '', 'part'); s.append(...c); return s };
    const bar = (text, v) => { const s = part(el('small', text), el('i')); s.className = 'bar'; s.setAttribute('aria-hidden', 'true'); if (v != null) s.style.setProperty('--v', v * 10 + '%'); else s.classList.add('none'); return s };                      // 藍色進幾成：這次的和量到的，上下對著看
    $('#l-text').replaceChildren(part(now.e.title, el('span', `　第 ${now.n + 1} 場`, 'n')), '\n', part(...name(0, now.e.blue, a)), el('span', '　', 'gap'), part(...name(1, now.e.red, b)), '\n',
      el('b', a + b ? `每 10 球藍色進 ${(10 * a / (a + b)).toFixed(1)}\u00a0球` : '還沒有人進球', 'sum'), part(a + b ? `（打 ${n} 場量到 ${want}）` : `（打 ${n} 場量到：每 10 球藍色進 ${want} 球）`), bar('現在', a + b ? 10 * a / (a + b) : null), bar('量到', now.e.share));
  }
  function done() { now.a += g.lost[2]; now.b += g.lost[0]; now.n++; again() }
  function stop() { now = null; $('#strip').hidden = true }
  buttons($('#l-speed'), [[1, '1 倍'], [2, '2 倍'], [4, '4 倍'], [8, '8 倍']]); radios($('#l-speed'), v => { speed = v; match.speed = v; mark($('#l-speed'), v) });
  return { show, done, stop, tell };
})();
