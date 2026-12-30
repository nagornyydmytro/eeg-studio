// «Оборудование» → «Проверка платы»: входы, A5P, связь, длительный тест, история. Ход и решения живут на сервере (hwlab.py), страница только показывает их.
(function () {
  const E = EEG, H = (E.hw = { d: null, ask: null, show: null, rep: null });
  const VIEW = 'hwcheck', num = (v, k = 2) => (v == null ? '—' : v.toLocaleString('ru-RU', { maximumFractionDigits: k })), cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : '');
  const KIND = {
    inputs: ['Все шесть входов', 'По очереди касаетесь выводов A0P … A5P, студия сама видит отклик. Около 2 минут.'],
    a5p: ['Отдельно вход A5P', 'Сравнение с соседом, повторные касания, рычажок и разъём VibZ+. Около 5 минут.'],
    link: ['Связь по Bluetooth', 'Потери, разрывы, задержки, частота и заряд. 2 минуты и одно переподключение.'],
    stability: ['Длительный тест', 'Плата работает 4 часа сама. Окно студии можно закрыть.'],
  };
  const CLS = { responds: 'ok', none: 'bad', unclear: 'warn', skipped: '', contact: 'warn' }, OUT = { ok: ['ok', 'в порядке'], issues: ['bad', 'есть замечания'], partial: ['warn', 'не закончена'] };
  const row = (lv, t, x, btn = '') => `<div class="ck ${lv}"><i></i><div><b>${E.esc(t)}</b>${x ? `<span>${E.esc(x)}</span>` : ''}</div>${btn}</div>`;
  const why = (v) => [cap(v.note), v.x50hz >= 2 ? `Рост 50 Гц: × ${num(v.x50hz, 1)}` : ''].filter(Boolean).join('. ');
  const kpi = (l) => `<div class="kpis hw-kpi">${l.map(([t, id, v = '—']) => `<div class="kpi"><b id="${id}">${v}</b><span>${t}</span></div>`).join('')}</div>`;
  const pin = (p, lever) => E.fig.board({ electrodes: p == null ? [] : [{ pin: `A${p}P`, role: 'plus', channel: p }], switches: lever ? { 6: 'CN' } : {} }, 0);

  // ---------- загрузка ----------
  const load = E.guard(async () => { H.d = await E.api('/api/hw'); if (H.show && (!H.rep || H.rep.id !== H.show)) await open(H.show); drawn = ''; paint(); });
  const open = async (id) => { H.rep = await E.api('/api/hw/reports/' + encodeURIComponent(id)); H.show = id; };
  const send = (path, body) => E.guard(async () => { Object.assign(H.d, await E.api('/api/hw/' + path, body || {})); paint(); })();
  E.on('hw', (m) => {
    if (!H.d) { H.d = { run: m.run }; return; }
    const was = H.d.run, more = m.run && was && m.run.points !== was.points;
    H.d.run = m.run && { ...m.run, timeline: (was && was.timeline) || [] };
    if (was && !m.run) { if (m.last && m.last.error) E.toast('Отчёт не сохранён: ' + m.last.error, true); if (m.last && m.last.id) { H.show = m.last.id; H.rep = null; } H.ask = null; if (E.view === VIEW) load(); return; }
    if (E.view !== VIEW) return;
    if (more) load(); else paint();
  });
  E.on('view', (v) => { if (v === VIEW) load(); });
  E.on('hello', () => { if (E.view === VIEW && H.d) load(); });
  ['state', 'stream', 'board'].forEach((t) => E.on(t, () => { if (E.view === VIEW && H.d) paint(); }));
  const charts = () => { if (E.view !== VIEW) return; if (H.d && H.d.run) lines(H.d.run.timeline, H.d.run.total_s); else if (H.rep && H.show) lines(H.rep.report.timeline, 3600 * (H.rep.report.hours_requested || 0)); };
  E.on('theme', charts); window.addEventListener('resize', charts);

  // ---------- экран ----------
  let drawn = '';
  function paint() {
    const d = H.d, r = d && d.run; if (E.view !== VIEW || !d || !E.state) return;
    const st = E.boardState(E.state), sig = JSON.stringify(r ? [r.kind, r.phase, r.step, r.live, r.points, Object.values(r.results || {}).map((x) => x.verdict + x.attempts)] : [H.ask, H.show, H.rep && H.rep.id, st.id, E.board.busy, E.board.error, (d.reports || []).length, d.recovering]);
    if (sig !== drawn) {
      drawn = sig; const box = $('#hcBody'), top = box.scrollTop;
      $('#hcAct').innerHTML = r ? (r.phase === 'saving' ? '' : '<button class="btn ghost" id="hcStop">Остановить</button>') : H.ask || H.show ? '<button class="btn ghost" id="hcBack">Все проверки</button>' : '';
      box.innerHTML = r ? (r.phase === 'saving' ? saving() : r.kind === 'stability' ? long(r) : r.kind === 'link' ? link(r) : touch(r)) : H.ask ? confirm(st) : H.show && H.rep ? report(H.rep) : menu(st);
      box.scrollTop = top; bind(r, st); charts();
    }
    if (r) live(r);
  }
  const train = (on) => (on ? '<p class="mut">Учебная проверка на симуляторе. Доказательством она не считается.</p>' : '');
  const saving = () => '<div class="hw-col"><div class="panel hc-big"><h2>Сохраняю отчёт</h2><p>Считаю всю запись. После длительного теста это занимает до нескольких минут.</p></div></div>';

  function menu(st) {
    const on = st.id === 'board' || st.id === 'sim', rep = H.d.reports || [];
    return `<div class="hw-col">
      ${st.id === 'board' ? '' : `<div class="rep-next"><span>${E.board.error ? `<b>Не получилось.</b> ${E.esc(E.board.error)}` : st.id === 'sim' ? 'Плата не подключена. На симуляторе можно попробовать порядок действий, но о плате это ничего не скажет.' : 'Для проверки нужна подключённая плата.'}</span><button class="btn" id="hcOn" ${E.board.busy ? 'disabled' : ''}>${E.board.busy ? 'Ищу плату…' : 'Подключить плату'}</button></div>`}
      <div class="panel auto"><div class="panel-t"><span>Проверки</span><span class="mut">Электродов на теле нет, USB отсоединён</span></div><div class="set-list">${Object.entries(KIND).map(([k, [t, x]]) => `<div class="set-row"><div><b>${t}</b><span>${x}</span></div><button class="btn ${st.id === 'board' ? '' : 'ghost'}" data-k="${k}" ${on && !H.d.recovering ? '' : 'disabled'}>${st.id === 'sim' ? 'Попробовать' : 'Начать'}</button></div>`).join('')}</div></div>
      <p class="mut">Студия измеряет и сохраняет числа. Готова ли плата к опытам, решают по этим отчётам отдельно.</p></div>
    <div class="hw-col"><div class="panel auto"><div class="panel-t"><span>История проверок</span></div>${rep.length ? `<div class="hc-hist">${rep.map((x) => { const o = OUT[x.outcome]; return `<button class="hc-h" data-r="${E.esc(x.id)}">${row(x.training ? '' : o[0], `${x.title}: ${x.training ? 'учебная' : o[1]}`, x.text)}<em>${x.at ? E.fmtDate(Date.parse(x.at) / 1000) : ''}</em></button>`; }).join('')}</div>` : `<p class="mut hc-pad">${H.d.recovering ? 'Восстанавливаю прерванную проверку…' : 'Проверок ещё не было.'}</p>`}</div></div>`;
  }

  function confirm(st) {
    const { kind, pins } = H.ask, d = H.d, sim = st.id === 'sim', long = kind === 'stability', f = d.forecast, warn = [];
    if (long && !sim) { warn.push([f.level, f.text]); if (d.power && d.power.on_ac === false) warn.push(['warn', 'Ноутбук работает от батареи. Подключите его к зарядке: на теле электродов нет, это безопасно.']); }
    if (long && d.disk) warn.push(['bad', d.disk]);
    if (d.usb && !sim) warn.push(['bad', 'К компьютеру подключён кабель USB платы. Отсоедините его.']);
    return `<div class="hw-col"><div class="panel hc-big"><h2>${pins ? `Повтор входа ${pins.map((p) => `A${p}P`).join(', ')}` : KIND[kind][0]}</h2>
      ${sim ? train(true) : `<ul class="wz-safe">${d.confirm.map((c) => `<li><span>${E.esc(c.text)}</span></li>`).join('')}${long ? '<li><span>Плата лежит рядом с компьютером, её не трогают</span></li>' : ''}</ul>`}
      ${warn.length ? `<div class="wz-chk">${warn.map(([l, t]) => row(l, t)).join('')}</div>` : ''}
      ${long ? `<p>${sim ? 'Учебный тест длится одну минуту.' : 'Окно студии можно закрыть, экран может погаснуть. Компьютер сам не заснёт, но крышку ноутбука не закрывайте. Опыты и записи в это время недоступны.'}</p>` : ''}
      ${sim ? '' : '<label class="switch"><input type="checkbox" id="hcOk"><i></i><span>Всё это выполнено</span></label>'}
      <div class="pp-acts row-acts"><button class="btn" id="hcGo" ${sim ? '' : 'disabled'}>${long ? (sim ? 'Начать' : 'Начать тест на 4 часа') : 'Начать'}</button></div></div></div>
    <div class="hw-col"><div class="panel auto"><div class="panel-t"><span>Где что на плате</span></div><div class="hw-wire">${pin(pins ? pins[0] : kind === 'a5p' ? 5 : kind === 'inputs' ? 0 : null)}<p class="mut">Выньте провода из гнёзд.</p></div></div></div>`;
  }

  // ---------- касания ----------
  const A5 = {
    neighbour: ['Коснитесь соседнего входа A4P', 'Он должен отозваться. Так видно, что касание работает.'], touch1: ['Коснитесь входа A5P', ''], touch2: ['Коснитесь A5P ещё раз', 'Проверяю, повторяется ли результат.'],
    lever: ['Снова коснитесь A5P', 'Рычажок теперь в другом положении.'], lever2: ['Коснитесь A5P ещё раз', 'Проверяю, повторяется ли реакция.'], reseat: ['Снова коснитесь A5P', 'VibZ+ вставлена заново.'], reseat2: ['Коснитесь A5P ещё раз', 'Проверяю, повторяется ли реакция.'],
  };
  const READY = {
    lever: ['Переставьте рычажок A5', ['Найдите снизу платы переключатель A5.', 'Сдвиньте его до упора в другое положение.', 'Уберите руки от платы.'], 'Готово'],
    reseat: ['Проверьте разъём VibZ+', ['Выключите плату.', 'Снимите VibZ+ и посмотрите, не погнуты ли ножки.', 'Вставьте её ровно и до упора, без силы.', 'Включите плату и дождитесь связи.'], 'Готово, плата включена'],
  };
  function touch(r) {
    const P = `A${r.pin}P`, a5 = r.kind === 'a5p', res = Object.entries(r.results), last = r.results[r.step], ph = r.phase;
    let t, x = '', b = '';
    if (ph === 'ready') { const q = READY[r.step]; t = q[0]; x = `<ol class="wz-ol">${q[1].map((s) => `<li>${s}</li>`).join('')}</ol>`; b = `<button class="btn" data-do="ready" ${r.live ? '' : 'disabled'}>${q[2]}</button><button class="btn ghost" data-do="skip">Пропустить этот шаг</button>`; }
    else if (!r.live) { t = 'Плата не отвечает'; x = '<p>Подключаюсь снова. Проверка продолжится сама.</p>'; }
    else if (ph === 'base') { t = 'Уберите руки от платы'; x = '<p>Запоминаю сигнал без касания.</p>'; }
    else if (ph === 'touch') {
      t = a5 ? A5[r.step][0] : `Коснитесь входа ${P}`; x = `<p>${(a5 && A5[r.step][1]) || ''} Палец на голый металл вывода. Держите, пока студия не скажет отпустить.</p>`;
      b = `<button class="btn ghost" data-do="no_reaction">Касаюсь, реакции нет</button>${r.training ? '<button class="btn" data-do="fake">Изобразить касание</button>' : ''}${a5 ? '' : '<button class="btn ghost" data-do="skip">Пропустить</button>'}`;
    } else if (ph === 'measure') { t = `Держите палец на ${P}`; x = '<p>Измеряю 5 секунд.</p>'; }
    else if (ph === 'review') { t = 'Входы проверены'; x = '<p>Есть замечания. Любой вход можно повторить, прежде чем сохранить отчёт.</p>'; b = '<button class="btn" data-do="save">Сохранить отчёт</button>'; }
    else { t = `${P} ${last ? last.result : ''}`; x = '<p>Отпустите.</p>'; }
    const name = (k, v) => (a5 ? { neighbour: 'Сосед A4P', touch1: 'A5P, первое касание', touch2: 'A5P, второе касание', lever: 'После рычажка', lever2: 'После рычажка, повтор', reseat: 'После разъёма', reseat2: 'После разъёма, повтор' }[k] : v.pin);
    const rows = a5 ? res : r.todo.map((p) => [String(p), r.results[p]]);
    return `<div class="hw-col"><div class="panel hc-big">${a5 ? '' : `<div class="hc-steps">${r.todo.map((p) => `<i class="${p === r.pin && ph !== 'review' ? 'on' : ''} ${r.results[p] ? CLS[r.results[p].verdict] : ''}">A${p}P</i>`).join('')}</div>`}
        <h2>${E.esc(t)}</h2>${x}<p id="hcWrong" class="hc-wrong" role="status"></p><div class="pp-acts row-acts">${b}</div>${train(r.training)}</div>
      <div class="panel auto"><div class="panel-t"><span>Реакция входов</span><span class="mut">во сколько раз выросли 50 Гц</span></div><div class="hc-bars" id="hcBars">${[0, 1, 2, 3, 4, 5].map((c) => `<div class="${c === r.pin ? 'on' : ''}"><b>A${c}P</b><span class="track"><i style="background:${E.fig.color({ role: 'plus', channel: c })}"></i><u style="left:${pos(H.d.yes || 5)}%"></u></span><em>—</em></div>`).join('')}</div><p class="mut hc-pad">Черта: с этого уровня вход считается ответившим.</p></div></div>
    <div class="hw-col"><div class="panel auto"><div class="panel-t"><span>${ph === 'ready' && r.step === 'lever' ? 'Нужный рычажок: нижний ряд, справа' : `Где вход ${P}`}</span></div><div class="hw-wire">${ph === 'ready' && r.step === 'lever' ? pin(null, true) + '<p class="mut">Положение на рисунке условное: сдвиньте рычажок в ту сторону, где его сейчас нет.</p>' : pin(r.pin)}</div></div>
      <div class="panel auto"><div class="panel-t"><span>Результаты</span></div><div class="wz-chk hc-pad">${rows.map(([k, v]) => (v ? row(CLS[v.verdict], `${name(k, v)}: ${v.result}`, why(v), a5 || !['touch', 'review'].includes(ph) ? '' : `<button class="btn ghost sm" data-do="repeat" data-p="${k}">Повторить</button>`) : row('', `A${k}P`, 'ещё не проверен'))).join('') || '<p class="mut">Пока пусто.</p>'}</div>
      ${a5 && res.length && ['touch', 'ready'].includes(ph) ? '<div class="hc-pad"><button class="btn ghost sm" data-do="repeat">Повторить последний шаг</button></div>' : ''}</div></div>`;
  }
  const pos = (x) => Math.max(0, Math.min(100, 100 * Math.log(Math.max(1, x)) / Math.log(50)));

  // ---------- связь и длительный тест ----------
  function link(r) {
    const q = { measure: ['Измеряю связь', 'Плата лежит спокойно, ничего делать не нужно.'], off: ['Выключите плату', 'Подождите 5 секунд и включите снова. Студия подключится сама.'], on: ['Включите плату', 'Студия ищет её и подключится сама.'], measure2: ['Проверяю после переподключения', 'Ещё 20 секунд.'] }[r.phase];
    return `<div class="hw-col"><div class="panel hc-big"><h2>${q[0]}</h2><p>${q[1]}</p><div class="pbar hc-p"><span id="hcLeft"></span><span class="track"><i id="hcBar"></i></span><b id="hcPct"></b></div>${r.phase === 'off' || r.phase === 'on' ? '<div class="pp-acts row-acts"><button class="btn ghost" data-do="skip">Пропустить переподключение</button></div>' : ''}${train(r.training)}</div>
      ${kpi([['Потеряно данных', 'hcLost'], ['Разрывов', 'hcGaps'], ['Повторных пакетов', 'hcDup'], ['Заряд платы', 'hcBat']])}</div>
    <div class="hw-col"><div class="panel hw-live"><div class="panel-t"><span>Каналы сейчас</span></div><canvas id="hcCv" role="img" aria-label="Живой сигнал всех каналов"></canvas></div></div>`;
  }
  const charts2 = `<div class="panel hc-chart"><div class="panel-t"><span>Потери по минутам, %</span><span class="mut">вместе с перерывами связи</span></div><canvas id="hcLoss" role="img" aria-label="График потерь"></canvas></div><div class="panel hc-chart"><div class="panel-t"><span>Заряд платы, %</span></div><canvas id="hcBatCv" role="img" aria-label="График заряда"></canvas></div>`;
  function long(r) {
    return `<div class="hw-col"><div class="panel hc-big"><h2 id="hcH"></h2><p>Окно можно закрыть: тест продолжится. Крышку ноутбука не закрывайте, плату не трогайте.</p><div class="pbar hc-p"><span id="hcLeft"></span><span class="track"><i id="hcBar"></i></span><b id="hcPct"></b></div><p id="hcWrong" class="hc-wrong" role="status"></p>${train(r.training)}</div>
      ${kpi([['Потеряно данных', 'hcLost'], ['Перерывов связи', 'hcBreaks'], ['Без связи', 'hcOff'], ['Заряд платы', 'hcBat']])}</div><div class="hw-col">${charts2}</div>`;
  }
  function lines(tl, total) {
    const a = $('#hcLoss'), b = $('#hcBatCv'); if (!a || !b) return; tl = tl || [];
    const hrs = total >= 7200, o = { xmin: 0, xmax: Math.max(60, total) / (hrs ? 3600 : 60), xticks: 4, xfmt: (v) => `${num(v, 1)} ${hrs ? 'ч' : 'мин'}`, margin: {} }, X = (p) => p.t_s / (hrs ? 3600 : 60);
    const L = tl.filter((p) => p.loss_pct != null), B = tl.filter((p) => p.battery != null), dots = tl.length < 3;
    CH.lines(a, [{ x: L.map(X), y: L.map((p) => p.loss_pct), color: E.css('--c3'), dots }], { ...o, ymin: 0, ymax: Math.max(1, ...L.map((p) => p.loss_pct)) });
    CH.lines(b, [{ x: B.map(X), y: B.map((p) => p.battery), color: E.css('--c4'), dots }], { ...o, ymin: 0, ymax: 100, yfmt: (v) => v.toFixed(0) });
  }

  function live(r) {
    const set = (id, v) => { const e = $('#' + id); if (e && e.textContent !== v) e.textContent = v; };
    if (r.live_ch) $$('#hcBars > div').forEach((el, c) => { const q = r.live_ch[c]; $('i', el).style.width = `${q.rail ? 100 : pos(q.x || 1)}%`; $('em', el).textContent = q.rail ? 'предел' : q.x == null ? '—' : `× ${num(q.x, 1)}`; el.classList.toggle('hit', q.hit); });
    if (r.kind === 'inputs' || r.kind === 'a5p') return set('hcWrong', r.wrong ? `Отзывается ${r.wrong}, а нужен A${r.pin}P. Проверьте надпись на плате.` : r.phase === 'touch' && r.phase_s > 20 && !(r.held > 0) ? `Реакции пока нет. Если палец точно на металле A${r.pin}P, нажмите «Касаюсь, реакции нет».` : '');
    const total = { measure2: 21, off: 0, on: 0 }[r.phase] ?? r.total_s, t = r.kind === 'link' ? r.phase_s : r.elapsed_s, f = total ? Math.min(1, t / total) : 0, all = r.counts.samples + r.counts.lost;
    set('hcLeft', total ? `Осталось ${E.fmtDur(Math.max(0, total - t))}` : r.phase === 'on' ? 'Жду связь' : 'Жду выключения'); set('hcPct', total ? `${Math.floor(100 * f)} %` : ''); if ($('#hcBar')) $('#hcBar').style.width = `${100 * f}%`;
    set('hcH', r.live ? 'Идёт длительный тест' : 'Связь прервалась, подключаюсь снова');
    set('hcWrong', r.usb ? 'Плату подключали к USB. Для теста от аккумулятора это замечание попадёт в отчёт.' : '');
    set('hcLost', all ? `${num(100 * r.counts.lost / all)} %` : '—'); set('hcGaps', String(r.counts.gaps)); set('hcDup', String(r.counts.dup)); set('hcBreaks', String(r.breaks)); set('hcOff', E.fmtDur(r.offline_s)); set('hcBat', r.battery == null ? '—' : `${r.battery} %`);
    if ($('#hcCv') && !document.hidden) E.drawLive($('#hcCv'), 5, [0, 1, 2, 3, 4, 5].map((c) => `A${c}P`));
  }

  // ---------- отчёт ----------
  function report({ report: d, line, intact }) {
    const o = OUT[line.outcome], a = d.first || d.analysis || (d.parts || [])[0], sum = (k) => (d.parts || (a ? [a] : [])).reduce((s, x) => s + (x[k] || 0), 0), ck = d.checks ? Object.entries(d.checks) : [];
    const n = sum('n_samples') + sum('lost_samples'), b = a && a.batch_interval_ms, note = line.training ? 'Учебная проверка на симуляторе. Доказательством она не считается.' : d.status_text || '';
    const inp = (d.inputs || []).map((x) => row(x.verdict ? CLS[x.verdict] : x.responds ? 'ok' : 'bad', `${x.pin}: ${x.result || (x.responds ? 'отвечает' : 'не отвечает')}`, why(x), `<button class="btn ghost sm" data-again="${x.channel - 1}">Повторить</button>`)).join('');
    const c = d.conclusion, li = (l) => `<ul class="cons">${l.map((x) => `<li>${E.esc(x)}</li>`).join('')}</ul>`, fi = d.free_input;
    return `<div class="hw-col"><div class="panel hc-big"><h2>${E.esc(c ? c.title : `${line.title}: ${line.training ? 'учебная проверка' : o[1]}`)}</h2>${note ? `<p>${E.esc(note)}</p>` : ''}${c ? `<h3>Что известно</h3>${li(c.can.length ? c.can : ['Данных для вывода нет.'])}<h3>Чего эта проверка не говорит</h3>${li(c.cannot)}<h3>Что делать</h3><p>${E.esc(c.next)}</p>` : ''}
        <div class="pp-acts row-acts"><button class="btn ghost" id="hcSave">${icon('download')}<span>Сохранить файл отчёта</span></button></div></div>
      ${d.stage === 'link' || d.stage === 'stability' ? kpi([['Потеряно данных', '', n ? `${num(100 * sum('lost_samples') / n)} %` : '—'], [d.stage === 'link' ? 'Разрывов' : 'Перерывов связи', '', d.stage === 'link' ? String(sum('gaps')) : String(d.breaks ?? Math.max(0, d.parts.length - 1))], ['Частота, Гц', '', a ? num(a.fs_by_host_clock, 1) : '—'], ['Заряд: начало и конец', '', d.battery_start == null ? '—' : `${d.battery_start} → ${d.battery_end ?? '—'} %`]]) : ''}
      ${d.loop_ms ? kpi([['Медиана', '', `${num(d.loop_ms.longest_wait.median, 0)} мс`], ['95 % не дольше', '', `${num(d.loop_ms.longest_wait.p95, 0)} мс`], ['Максимум', '', `${num(d.loop_ms.longest_wait.max, 0)} мс`], ['Измерений', '', String(d.loop_ms.longest_wait.n)], ['Потеряно данных', '', `${num(d.lost_pct)} %`], ['Зависаний', '', String(d.stalls + d.page_stalls)]]) + `<div class="panel auto"><p class="mut hc-pad">${E.esc(d.scope)}</p></div>` : ''}
      ${inp ? `<div class="panel auto"><div class="panel-t"><span>Входы</span></div><div class="wz-chk hc-pad">${inp}</div></div>` : ''}
      ${d.steps && d.steps.length ? `<div class="panel auto"><div class="panel-t"><span>Касания по порядку</span></div><div class="wz-chk hc-pad">${d.steps.map((x) => row(CLS[x.verdict], `${x.pin}: ${x.result}`, [{ lever: 'после рычажка', lever2: 'после рычажка', reseat: 'после разъёма', reseat2: 'после разъёма', neighbour: 'соседний вход' }[x.step], why(x)].filter(Boolean).map(cap).join('. '))).join('')}${fi ? row(fi.quiet ? 'warn' : '', 'Без касания', `50 Гц на A5P: ${num(fi.a5p.mains_adc, 1)} отсчёта, у соседей обычно ${num(fi.neighbours_median.mains_adc, 1)}`) : ''}</div></div>` : ''}
      ${ck.length ? `<div class="panel auto"><div class="panel-t"><span>Технические условия</span></div><div class="wz-chk hc-pad hc-two">${ck.map(([k, v]) => row(v ? 'ok' : 'bad', cap(k))).join('')}</div></div>` : ''}</div>
    <div class="hw-col">${d.stage === 'stability' ? charts2 : ''}
      <div class="panel auto"><div class="panel-t"><span>Подробности</span></div><dl class="st-spec"><dt>Когда</dt><dd>${E.fmtDate(Date.parse(d.measured_at) / 1000)}</dd><dt>Источник</dt><dd>${E.esc(d.source || '—')}</dd>${d.device ? `<dt>Плата</dt><dd>${E.esc(d.device.name || '—')}</dd>` : ''}
        ${a ? `<dt>Записано</dt><dd>${E.fmtDur(sum('signal_s') || sum('duration_s'))}</dd><dt>Повторные пакеты</dt><dd>${sum('duplicates')}</dd><dt>Не по порядку</dt><dd>${sum('out_of_order')}</dd>${b ? `<dt>Между пачками</dt><dd>обычно ${num(b.p50, 0)} мс, в худшем случае ${num(b.max, 0)} мс</dd>` : ''}` : ''}
        ${d.loop_ms ? `<dt>Самые свежие данные</dt><dd>обычно ${num(d.loop_ms.newest_data.median, 0)} мс до лампы</dd><dt>Не показано страницей</dt><dd>${d.not_shown} из ${d.updates}</dd>${d.clock_refused ? `<dt>Без точного времени</dt><dd>${d.clock_refused}</dd>` : ''}<dt>Перерыв в решениях</dt><dd>${d.stalls ? `${num(d.longest_stall_s, 1)} с` : 'не было'}</dd><dt>Страница не обновлялась</dt><dd>${d.page_stalls ? `до ${num(d.longest_page_stall_s, 1)} с` : 'не было'}</dd><dt>Перерывов связи</dt><dd>${d.breaks}</dd><dt>Точность часов</dt><dd>± ${num(d.clock_uncertainty_ms, 1)} мс</dd>` : ''}
        ${d.offline_s ? `<dt>Без связи</dt><dd>${E.fmtDur(d.offline_s)}</dd>` : ''}<dt>Версия студии</dt><dd class="path" translate="no">${E.esc([d.app_version, (d.code_sha || '').slice(0, 7)].filter(Boolean).join(', ') || '—')}</dd>
        ${intact == null ? '' : `<dt>Файл отчёта</dt><dd>${intact ? 'не изменялся' : 'изменён после сохранения'}</dd>`}</dl></div></div>`;
  }

  function bind(r) {
    const box = $('#hcBody'), on = (s, f) => { const e = $(s); if (e) e.onclick = f; };
    on('#hcStop', () => send('stop')); on('#hcBack', () => { H.ask = H.show = H.rep = null; load(); }); on('#hcOn', E.connectBoard);
    $$('[data-k]', box).forEach((b) => (b.onclick = () => { H.ask = { kind: b.dataset.k }; load(); }));
    $$('[data-again]', box).forEach((b) => (b.onclick = () => { H.ask = { kind: 'inputs', pins: [+b.dataset.again] }; H.show = null; load(); }));
    $$('[data-r]', box).forEach((b) => (b.onclick = () => { H.show = b.dataset.r; H.rep = null; load(); }));
    $$('[data-do]', box).forEach((b) => (b.onclick = () => { b.disabled = true; send('act', { do: b.dataset.do, ...(b.dataset.p ? { pin: +b.dataset.p } : {}) }).finally(() => { b.disabled = false; }); }));
    if ($('#hcOk')) $('#hcOk').onchange = (e) => ($('#hcGo').disabled = !e.target.checked);
    on('#hcGo', () => { const c = {}; if ($('#hcOk')) H.d.confirm.forEach((x) => (c[x.id] = $('#hcOk').checked)); H.show = H.rep = null; send('start', { ...H.ask, confirm: c }); });
    on('#hcSave', E.guard(async () => { const u = URL.createObjectURL(await (await fetch(`/api/hw/reports/${encodeURIComponent(H.show)}/file`, { headers: { 'X-EEG-Token': E.token } })).blob()), l = document.createElement('a'); l.href = u; l.download = H.show + '.json'; l.click(); setTimeout(() => URL.revokeObjectURL(u), 5000); }));
  }
})();
