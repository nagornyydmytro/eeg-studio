// Экран «Результаты»: отчёт по эксперименту, история участника, динамика, сравнение участников.
(function () {
  const E = EEG;
  const TABS = [['report', 'По опытам'], ['trend', 'Динамика'], ['compare', 'Сравнение'], ['people', 'Участники']];
  const WAIT = 'Изображение готовится само.';
  let tab = 'report', H = null, sel = null, metric = null, grp = null, protoSel = 'alpha_eyes', seq = 0;
  const nf = (v, d) => (v == null ? '—' : (+v).toLocaleString('ru-RU', { maximumFractionDigits: d ?? (Math.abs(v) >= 100 ? 0 : Math.abs(v) >= 10 ? 1 : 2) }));
  const when = (t) => new Date(t * 1000).toLocaleString('ru-RU', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' });
  const unit = (u) => (u ? ' ' + u : '');
  const adcOf = (r) => ({ 'отсчёты АЦП': 'АЦП', 'мкВ, синтетика': 'мкВ (синт.)', 'единицы не указаны': 'ед. файла' }[r.unit] || r.unit || { simulator: 'мкВ (синт.)', dataset: 'ед. файла' }[r.source_kind] || 'АЦП'), U = (r, u) => (u || '').replace('АЦП', adcOf(r));  // у платы только отсчёты АЦП, у симулятора синтетические мкВ, у импорта единица файла
  const LV = { clear: 'ok', described: 'ok', weak: 'warn', absent: 'dim', insufficient: 'dim' };
  const montageName = {};
  const loadNames = async () => { const g = await E.guides(); Object.values(g.guides).forEach((x) => x.montages.forEach((m) => (montageName[m.id] = m.title))); };
  const mname = (id) => (id ? montageName[id] || id : 'схема не записана');

  function tabs() {
    const many = (E.state.profiles || []).filter((p) => !p.archived).length > 1; if (!many && tab === 'people') tab = 'report';
    $('#resTabs').innerHTML = TABS.filter(([k]) => many || k !== 'people').map(([k, t]) => `<button class="tab ${k === tab ? 'on' : ''}" data-t="${k}">${t}</button>`).join('');
    $$('#resTabs .tab').forEach((b) => (b.onclick = () => { tab = b.dataset.t; draw(); }));
  }
  async function load(force) {
    if (!H || force) { $('#resBody').innerHTML = '<div class="empty">Готовлю отчёты…</div>'; await loadNames(); [H] = await Promise.all([E.api('/api/history'), E.diary.load().catch(() => E.toast('Дневник не прочитан, отчёты доступны', true))]); }
    draw();
  }
  E.openResult = E.guard(async (sid) => { sel = sid; tab = 'report'; H = null; if (E.view !== 'results') E.show('results'); else await load(true); });

  function draw() {
    tabs();
    if (tab === 'people') return E.guard(people)();
    if (tab === 'compare') return E.guard(E.compareTab)($('#resBody'), { nf, when, mname, on: () => tab === 'compare', charts: (f) => { charts.redraw = f || (() => {}); requestAnimationFrame(charts.redraw); } });
    if (tab === 'report' && sel && !H.results.some((r) => r.session === sel)) {  // отчёта по выбранной записи нет: объясняем, а не показываем другой
      const why = H.errors[sel]; sel = null;
      if (why) { $('#resBody').innerHTML = E.empty('flask', 'Отчёт не получился', E.esc(String(why))[0].toUpperCase() + E.esc(String(why)).slice(1) + '. Сама запись сохранена.', null, ['К экспериментам', 'experiments']); return; }
    }
    if (tab === 'trend') return trend();
    if (!H.results.length) { $('#resBody').innerHTML = E.empty('flask', 'Отчётов пока нет', 'Проведите первый эксперимент: отчёт появится здесь сам.', null, ['К экспериментам', 'experiments']); return; }
    return report();
  }

  // ---------- отчёт ----------
  function report() {
    if (!H.results.some((r) => r.session === sel)) sel = H.results[0].session;
    $('#resBody').innerHTML = `<div class="st-grid"><div class="st-list">${H.results.map((r) => `<button class="st-item ${r.session === sel ? 'on' : ''}" data-s="${r.session}"><span class="t">${E.esc(r.title)}${r.simulated ? '<span class="tag warn sim">синтетика</span>' : ''}</span>
      <span class="s">${when(r.started)} · ${E.esc(r.verdict.title)}</span></button>`).join('')}<button class="btn ghost" id="resCsv">${icon('download')}<span>Таблица всех отчётов</span></button>
      ${Object.keys(H.errors).length ? `<div class="mut">Не удалось обработать записей: ${Object.keys(H.errors).length}. Их можно открыть в разделе «Записи».</div>` : ''}</div><div class="st-detail" id="resView"></div></div>`;
    $$('[data-s]', $('#resBody')).forEach((b) => (b.onclick = () => { sel = b.dataset.s; report(); }));
    $('#resCsv').onclick = E.guard(async () => save(await (await E.api('/api/history/export')).blob(), 'eeg-results.csv'));
    E.guard(one)(sel);
  }
  const save = (blob, name) => { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); };
  async function one(sid) {
    const my = ++seq, v = $('#resView'); v.innerHTML = '<div class="empty">Считаю…</div>';
    const r = await E.api('/api/results/' + sid); if (my !== seq || !$('#resView')) return;
    const keys = Object.keys(r.metrics).filter((k) => r.metrics[k] != null), head = [r.main, ...keys.filter((k) => k !== r.main)].filter((k) => keys.includes(k));
    const base = (k) => (r.baseline && r.baseline.ready && r.baseline.metrics[k] ? `<em>обычно ${nf(r.baseline.metrics[k].median)}, от ${nf(r.baseline.metrics[k].min)} до ${nf(r.baseline.metrics[k].max)}</em>` : '');
    v.innerHTML = `<div class="rep-head"><div><h2>${E.esc(r.verdict.title)}</h2><p>${E.esc(r.verdict.text)}</p><div class="mut">${E.esc(r.title)} · ${when(r.started)} · ${E.esc(mname(r.setup && r.setup.montage_id))}${r.simulated && !E.demo.on() ? ' · синтетика' : ''}</div><div class="mut rep-dy" id="rpDy"></div></div>
        <div class="rep-act"><button class="btn" id="rpAgain">${icon('replay')}<span>Повторить</span></button><button class="btn ghost" id="rpLab">${icon('eye')}<span>Исследовать</span></button><button class="btn ghost" id="rpCmp">${icon('shapes')}<span>Сравнить</span></button></div></div>
      <div class="rep-files"><button class="btn ghost" id="rpOpen">${icon('eye')}<span>Открыть изображение</span></button>
        <details class="mnu" id="rpMenu"><summary class="btn ghost">${icon('download')}<span>Сохранить</span></summary><div class="mnu-b"><button id="rpSave">Изображение PNG</button><button data-f="pdf">PDF</button><button data-f="csv?part=metrics">Показатели, CSV</button><button data-f="csv?part=trials">Испытания, CSV</button><button id="rpJson">JSON</button><hr><button id="rpRedo">Сформировать изображение заново</button></div></details>
        <button class="btn ghost" id="rpRaw">${icon('wave')}<span>Запись</span></button><span class="mut" id="rpImg">${r.image ? '' : WAIT}</span></div>
      ${head.length ? `<div class="kpis">${head.slice(0, 8).map((k) => `<div class="kpi"><b>${nf(r.metrics[k])}<small>${unit(U(r, r.info[k].unit))}</small></b><span>${r.info[k].label}</span>${base(k)}</div>`).join('')}</div>` : ''}
      ${head.slice(0, 8).some(base) ? `<div class="mut">«Обычно» — середина и размах ваших прежних таких же записей, их ${r.baseline.have}. Это не медицинская норма.</div>` : ''}
      ${r.baseline && !r.baseline.ready && head.length ? `<div class="mut">Личная норма появится после ${r.baseline.need} таких записей. Предыдущих пока: ${r.baseline.have}.</div>` : ''}
      ${nextRow(r)}
      <div class="fg-grid" id="rpFigs"></div>
      <div class="res-grid" id="rpCharts"></div><div id="rpSample"></div>
      <div class="res-grid"><div class="panel auto"><div class="panel-t"><span>Качество записи</span></div><div class="flags">${quality(r)}</div></div>
        <div class="panel auto"><div class="panel-t"><span>Насколько можно доверять</span></div><div class="flags">${notes(r.notes)}</div></div></div>
      <details class="adv"><summary>Методика и воспроизводимость</summary><div class="flags"><div>Метод ${r.method}, версия ${r.version}. Правила одинаковы для всех участников и не меняются под результат.</div>
        <div>Отпечаток расчёта: <code>${r.digest}</code> <button class="btn ghost sm" id="rpVer">Пересчитать и сверить</button></div>
        <div class="mut" style="overflow-wrap:anywhere">${E.esc(JSON.stringify(r.params))}</div></div></details>`;
    VZ.figures($('#rpFigs'), r); charts(r); wireNext(r); files(r); state(r); E.openSample(r, $('#rpSample'));
    $('#rpAgain').onclick = E.guard(async () => { const p = await E.findProtocol(r.protocol); if (!p) throw new Error('Этот протокол больше не в каталоге'); E.openWizard(p, { repeat: true, montage: r.setup && r.setup.montage_id }); });
    $('#rpLab').onclick = () => E.openExplorer(r.session);
    $('#rpRaw').onclick = () => E.openRecord(sid);
    $('#rpCmp').onclick = () => { E.compareWith(sid); tab = 'compare'; draw(); };
    $('#rpVer').onclick = E.guard(async () => { const q = await E.api(`/api/results/${sid}/verify`, {}); E.toast(q.same ? 'Совпало: расчёт воспроизводится' : 'Не совпало: код расчёта изменился без смены версии', !q.same); });
    $('#rpJson').onclick = () => save(new Blob([JSON.stringify(r, null, 1)], { type: 'application/json' }), `eeg-${sid}.${r.method}.v${r.version}.json`);
  }
  // ---------- изображение и файлы отчёта ----------
  const dataUrl = (b) => new Promise((ok, no) => { const f = new FileReader(); f.onload = () => ok(f.result); f.onerror = () => no(new Error('Изображение не прочиталось')); f.readAsDataURL(b); });
  function files(r) {
    const u = `/api/results/${r.session}/`, box = $('.rep-files'), stem = `eeg-${r.session}.${r.method}.v${r.version}`, note = $('#rpImg');
    const wait = (text, f) => E.guard(async () => {  // пока рисуется, повторное нажатие ничего не запускает
      $$('button', box).forEach((b) => (b.disabled = true)); note.textContent = text;
      try { await f(); } finally { $$('button', box).forEach((b) => (b.disabled = false)); note.textContent = ''; }
    });
    const img = async () => (await E.api(u + 'image')).blob();
    $('#rpOpen').onclick = wait('Открываю изображение…', async () => viewer(r, await img()));
    $('#rpSave').onclick = wait('Готовлю изображение…', async () => save(await img(), stem + '.png'));
    $('#rpRedo').onclick = wait('Формирую заново…', async () => { await E.api(u + 'image', {}); E.toast('Изображение сформировано заново'); });
    $$('[data-f]', box).forEach((b) => (b.onclick = wait('Готовлю файл…', async () => { const k = b.dataset.f; save(await (await E.api(u + k)).blob(), k === 'pdf' ? stem + '.pdf' : `${stem}.${k.endsWith('trials') ? 'trials' : 'metrics'}.csv`); })));
  }
  async function viewer(r, blob) {
    const src = await dataUrl(blob), m = document.createElement('div'); m.className = 'modal'; m.id = 'imgModal';
    m.innerHTML = `<div class="modal-card img-card" role="dialog" aria-label="Изображение отчёта"><div class="img-bar"><b>${E.esc(r.title)}, ${when(r.started)}</b><span><button class="btn ghost sm" id="imZoom">Крупнее</button><button class="btn ghost sm" id="imSave">Сохранить изображение</button><button class="btn sm" id="imClose">Закрыть</button></span></div>
      <div class="img-scroll" tabindex="0"><img alt="Отчёт: ${E.esc(r.verdict.title)}" src="${src}"></div></div>`;
    const back = document.activeElement, close = () => { document.removeEventListener('keydown', esc); m.remove(); if (back && back.isConnected) back.focus(); }, esc = (e) => { if (e.key === 'Escape') close(); };
    document.addEventListener('keydown', esc); document.body.appendChild(m); $('.img-scroll', m).focus();
    m.onclick = (e) => { if (e.target === m) close(); }; $('#imClose').onclick = close;
    $('#imZoom').onclick = (e) => { e.target.textContent = m.classList.toggle('zoom') ? 'По ширине' : 'Крупнее'; };
    $('#imSave').onclick = () => save(blob, `eeg-${r.session}.${r.method}.v${r.version}.png`);
  }
  // отметка дневника к этой записи
  function state(r) {
    const e = E.diary.of(r), el = $('#rpDy');
    el.innerHTML = `${e ? 'Состояние: ' + E.diary.text(e) + '. ' : ''}<button class="lnk" id="rpMark">${e ? 'Изменить отметку' : 'Отметить самочувствие'}</button>`;
    $('#rpMark').onclick = E.guard(async () => { if (await E.diary.form(E.diary.day(r.started), r.session, r.title)) state(r); });
  }
  // «Что дальше»: совет считает сервер (advice.py), здесь строка и кнопка
  const again = (r) => r.next.same && !r.next.check && r.next.montage === (r.setup || {}).montage_id;  // это та же кнопка «Повторить», что стоит вверху
  const nextRow = (r) => (r.next ? `<div class="rep-next"><span>${E.esc(r.next.text)}</span>${again(r) ? '' : `<button class="btn ghost" id="rpNext">${icon('play')}<span>${E.esc(r.next.button)}</span></button>`}</div>` : '');
  const wireNext = (r) => {
    const n = r.next, b = $('#rpNext'); if (!b) return;
    b.onclick = E.guard(async () => {
      if (!n.same) return E.openProtocol(n.protocol, n.montage);
      E.openWizard(await E.findProtocol(n.protocol), { repeat: !n.check && n.montage === (r.setup || {}).montage_id, montage: n.montage });
    });
  };
  // главное видно сразу, остальное раскрывается
  const notes = (l) => { const li = (a) => a.map((n) => `<div>${E.esc(n)}</div>`).join(''); return !l.length ? '<div>Особых ограничений не найдено.</div>' : l.length < 5 ? li(l) : `${li(l.slice(0, 3))}<details class="more"><summary>Ещё ${l.length - 3}</summary>${li(l.slice(3))}</details>`; };
  function quality(r) {
    const q = r.quality, e = r.epochs, ok = (b, t) => `<div class="${b ? 'ok' : 'bad'}">${t}</div>`;
    return [ok(q.lost_pct < 1, `Потеряно отсчётов: ${nf(q.lost_pct)} %${q.gaps ? `, разрывов: ${q.gaps}` : ''}`),
      e ? ok(e.clean >= e.total / 2, `Пригодных окон: ${e.clean} из ${e.total}`) : '', e && e.rejected ? `<div>Исключено: ${Object.entries(e.reasons).map(([k, n]) => `${E.esc(k)} — ${n}`).join(', ')}</div>` : '',
      ...q.channels.map((c) => ok(!c.flat && c.saturated < 1 && c.line_share < .5, `${E.esc(c.name)}: ${c.flat ? 'нет сигнала' : `помеха от сети ${nf(100 * c.line_share, 0)} %, предел измерения ${nf(c.saturated)} %`}`)),
      `<div class="mut">Длительность ${E.fmtDur(q.duration_s)}</div>`].join('');
  }
  const panel = (t, s, body) => `<div class="panel"><div class="panel-t"><span>${t}</span><span class="mut">${s || ''}</span></div>${body}</div>`;
  const pairBars = (rows, a, b, la, lb, title, sub, fmt = nf) => {
    const max = Math.max(...rows.flatMap((r) => [r[a] || 0, r[b] || 0])) || 1, W = 100 / rows.length;
    return panel(title, sub, `<div class="bars">${rows.map((r) => `<div class="bg ${r.dim ? 'dim' : ''}" style="width:${W}%"><div class="bb">${[[a, '--c1'], [b, '--c4']].map(([k, c]) => `<div><b>${r[k] == null ? '—' : fmt(r[k])}</b><i style="height:${100 * (r[k] || 0) / max}%;background:var(${c})"></i></div>`).join('')}</div><span>${r.name}</span></div>`).join('')}</div>
      <div class="lgd"><span><i style="background:var(--c1)"></i>${la}</span><span><i style="background:var(--c4)"></i>${lb}</span></div>`);
  };
  const table = (head, rows) => `<table class="tb"><thead><tr>${head.map((h) => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr class="${r.dim ? 'dim' : ''}">${r.c.map((x) => `<td>${x}</td>`).join('')}</tr>`).join('')}</tbody></table>`;
  function charts(r) {
    const box = $('#rpCharts'); let h = ''; const after = [];
    if (r.spectra) { h += panel('Спектр', `log₁₀ мощности, ${adcOf(r)}²/Гц; частота, Гц`, '<canvas id="rpSp"></canvas><div class="lgd"><span><i style="background:var(--c1)"></i>глаза открыты</span><span><i style="background:var(--c4)"></i>глаза закрыты</span></div>');
      after.push(() => { const s = r.spectra, x = s.freqs.filter((f) => f >= 2 && f <= 40), at = (a) => s.freqs.map((f, i) => [f, a[i]]).filter(([f]) => f >= 2 && f <= 40).map(([, v]) => Math.log10(v + 1e-9));
        CH.lines($('#rpSp'), [{ x, y: at(s.open), color: E.css('--c1'), width: 2 }, { x, y: at(s.closed), color: E.css('--c4'), width: 2 }], { xmin: 0, xmax: 40, xticks: 8, bands: [['alpha', 8, 13]] }); }); }
    if (r.cycles) {
      const c = (k) => r.cycles.map((q) => ({ name: `Цикл ${q.cycle}`, dim: !q.valid, a: q.open[k], b: q.closed[k] }));
      h += pairBars(c('abs'), 'a', 'b', 'открыты', 'закрыты', 'Абсолютная мощность 8–13 Гц', adcOf(r) + '²');
      h += pairBars(c('rel').map((q) => ({ ...q, a: q.a == null ? null : q.a * 100, b: q.b == null ? null : q.b * 100 })), 'a', 'b', 'открыты', 'закрыты', 'Доля 8–13 Гц', '% от 1–45 Гц');
      h += panel('По циклам', 'окна по 2 секунды', table(['Цикл', 'Окон: открыты', 'Окон: закрыты', 'Отношение', ''], r.cycles.map((q) => ({ dim: !q.valid, c: [q.cycle, `${q.open.kept} из ${q.open.total}`, `${q.closed.kept} из ${q.closed.total}`, q.valid ? nf(q.ratio) : '—', q.valid ? 'учтён' : 'мало чистых данных'] })))
        + `<div class="flags"><div class="mut">Проверка устойчивости: ${r.sensitivity.map((s) => `${s.name} — ${s.ratio == null ? 'нет данных' : nf(s.ratio)}`).join('; ')}.</div></div>`);
    }
    if (r.timeline) h += panel('Исключённые участки', 'время записи', `<div class="tline">${r.timeline.map((t) => `<i class="${t.why ? 'bad' : t.cls === 'eyes_closed' ? 'cl' : 'op'}" title="${t.t} с: ${E.esc(t.why || 'пригодно')}"></i>`).join('')}</div><div class="lgd"><span><i style="background:var(--c1)"></i>открыты</span><span><i style="background:var(--c4)"></i>закрыты</span><span><i style="background:var(--s3)"></i>исключено</span></div>`);
    if (r.table) { const B = ['delta', 'theta', 'alpha', 'beta', 'gamma'], N = ['Дельта', 'Тета', 'Альфа', 'Бета', 'Гамма'];
      h += panel('Доля диапазонов', '% от 1–45 Гц', table(['Условие', ...N, 'Окон'], r.table.map((t) => ({ dim: !t.rel, c: [E.esc(t.label), ...B.map((b) => (t.rel ? nf(t.rel[b], 1) : '—')), `${t.kept} из ${t.total}`] })))); }
    if (r.trials) h += pairBars(r.trials.map((t) => ({ name: t.trial, a: t.relax, b: t.grip })), 'a', 'b', 'расслаблено', 'сжато', 'Сила сигнала мышцы', adcOf(r));
    if (r.nf) E.nfReport(r, { panel, table }, (x, f) => { h += x; if (f) after.push(f); });
    if (r.mi || r.method === 'hand') E.lamp.report(r, { panel, table, nf }, (x, f) => { h += x; if (f) after.push(f); });
    if (r.pairs) h += panel('Сравнение пар', 'угадывание 50 %', table(['Пара', 'Верно', 'p с поправкой', 'По одним помехам', 'Ожидаемый рисунок', 'Итог'], r.pairs.map((q) => ({ dim: q.acc == null, c: q.acc == null ? [E.esc(q.title), '—', '—', '—', '—', E.esc(q.why)] : [E.esc(q.title), nf(q.acc, 0) + ' %', nf(q.p_holm, 3), nf(q.art_acc, 0) + ' %', q.pattern ? 'есть' : 'нет', q.ok ? 'различается' : 'не подтверждено'] }))));
    if (r.levels) h += pairBars(r.levels.map((q) => ({ name: q.cycle, a: q.effort_half, b: q.effort_max })), 'a', 'b', 'вполсилы', 'полное усилие', 'Сила сигнала мышцы', adcOf(r)) + panel('Половина усилия по циклам', '% от полного', table(['Цикл', 'Доля'], r.levels.map((q) => ({ c: [q.cycle, nf(q.share, 0) + ' %'] }))));
    if (r.holds) r.holds.forEach((q, i) => { h += panel(`Медианная частота, удержание ${i + 1}`, `Гц, изменение за минуту ${nf(q.slope, 0)} %`, `<canvas id="rpMf${i}"></canvas>`); after.push(() => CH.lines($('#rpMf' + i), [{ x: q.t, y: q.mdf, color: E.css('--c1'), dots: true }], { xfmt: (v) => nf(v, 0) + ' с' })); });
    if (r.spectrum) { h += panel('Спектр с закрытыми глазами', `log₁₀ мощности, ${adcOf(r)}²/Гц; частота, Гц`, '<canvas id="rpIaf"></canvas>'); after.push(() => CH.lines($('#rpIaf'), [{ x: r.spectrum.freqs, y: r.spectrum.power.map((v) => Math.log10(v + 1e-9)), color: E.css('--c4'), width: 2 }], { xmin: 0, xmax: 45, xticks: 9, bands: [['alpha', 7, 13]] })); }
    if (r.sync) h += panel('Время показа по данным браузера', 'физические задержки экрана и звука не измерены', table(['Показатель', 'Значение'], r.sync.map((t) => ({ c: [E.esc(t.label), `${nf(t.value)} ${E.esc(t.unit)}`] }))));
    if (r.rr) { h += panel('Интервалы между ударами', 'секунды', '<canvas id="rpRr"></canvas>'); after.push(() => CH.lines($('#rpRr'), [{ x: r.rr.map((_, i) => i + 1), y: r.rr, color: E.css('--c3'), dots: true }], { yfmt: (v) => nf(v, 2) })); }
    if (r.table_eog) h += panel('Отклонение сигнала', adcOf(r), table(['Взгляд', 'Обычное отклонение'], r.table_eog.map((t) => ({ c: [E.esc(t.label), nf(t.median)] }))));
    if (r.waves && r.waves.length) { h += panel('Средний ответ на звук', `${adcOf(r)}; секунды от звука`, '<canvas id="rpEr"></canvas>' + `<div class="lgd">${r.waves.map((q, i) => `<span><i style="background:var(--c${i})"></i>${E.esc(q.label)}, ${q.n}</span>`).join('')}</div>`);
      after.push(() => CH.lines($('#rpEr'), r.waves.map((q, i) => ({ x: r.times.slice(0, q.mean.length), y: q.mean, color: E.chColor(i), width: 2 })), { xfmt: (v) => nf(v, 1) })); }
    box.innerHTML = h; charts.redraw = () => { if (box.isConnected) after.forEach((f) => f()); };  // вкладку могли уже сменить
    requestAnimationFrame(charts.redraw);
  }

  // ---------- динамика ----------
  const gkey = (r) => [r.protocol, r.method, r.version, r.montage, r.source_kind, adcOf(r)].join('|');
  let beside = 'sleep_h';
  function trend() {
    const D = E.diary, names = Object.fromEntries(H.results.map((r) => [r.session, `${r.title}, ${when(r.started)}`])), wire = () => D.wire($('#resBody'), names, trend);
    const G = {}; H.results.filter((r) => Object.keys(r.metrics).length).forEach((r) => (G[gkey(r)] ||= []).push(r));
    const ks = Object.keys(G).sort((a, b) => G[b].length - G[a].length); if (!ks.length) { $('#resBody').innerHTML = E.empty('flask', 'Пока нечего сравнивать', 'Нужны записи с готовым отчётом.') + D.panel(names); wire(); charts.redraw = () => {}; return; }
    if (!G[grp]) grp = ks[0];
    const rows = [...G[grp]].sort((a, b) => a.started - b.started), ms = Object.keys(H.info).filter((k) => rows.some((r) => r.metrics[k] != null)); if (!ms.includes(metric)) metric = rows[0].main;
    const v = rows.filter((r) => r.metrics[metric] != null), st = v.map((r) => D.of(r) || {}), hasSt = st.some((e) => e[beside] != null);
    $('#resBody').innerHTML = `<div class="rep-tools"><label class="sel"><span>Эксперимент</span><select id="trG">${ks.map((k) => `<option value="${E.esc(k)}" ${k === grp ? 'selected' : ''}>${E.esc(G[k][0].title)}: ${E.esc(mname(G[k][0].montage))}, ${E.kindLabel(G[k][0].source_kind)} (${G[k].length})</option>`).join('')}</select></label>
      <label class="sel"><span>Показатель</span><select id="trM">${ms.map((k) => `<option value="${k}" ${k === metric ? 'selected' : ''}>${H.info[k].label}</option>`).join('')}</select></label>
      <label class="sel"><span>Рядом из дневника</span><select id="trD">${Object.entries(D.FIELDS).map(([k, t]) => `<option value="${k}" ${k === beside ? 'selected' : ''}>${t}</option>`).join('')}</select></label></div>
      <div class="panel trend"><div class="panel-t"><span>${H.info[metric].label}${H.info[metric].unit ? ', ' + U(rows[0], H.info[metric].unit) : ''}</span><span class="mut" id="trNorm"></span></div><canvas id="trCv" role="img" aria-label="Показатель по записям и личная норма"></canvas><div class="lgd"><span><i style="background:var(--s3)"></i>размах прежних записей (норма), черта — их середина</span><span>обведено — вне прежнего размаха; пустой кружок — данных мало</span></div></div>
      ${hasSt ? `<div class="panel trend dy"><div class="panel-t"><span>${D.FIELDS[beside]}</span><span class="mut">те же записи по порядку; совпадение не означает причину</span></div><canvas id="trDy"></canvas></div>` : `<div class="mut">В дневнике нет отметок «${D.FIELDS[beside]}» к этим записям.</div>`}
      <div class="panel auto">${table(['Дата', H.info[metric].label + (H.info[metric].unit ? ', ' + U(rows[0], H.info[metric].unit) : ''), 'Вывод', 'Состояние', ''], [...rows].reverse().map((r) => ({ dim: r.verdict.level === 'insufficient', c: [when(r.started), nf(r.metrics[metric]), E.esc(r.verdict.title), `<span class="brk">${D.text(D.of(r)) || '—'}</span>`, `<button class="btn ghost sm" data-m="${r.session}">Отметить</button> <button class="btn ghost sm" data-o="${r.session}">Открыть</button>`] })))}</div>
      <div class="mut">Сравниваются только записи с одинаковым экспериментом, схемой подключения, методикой и источником.${H.info[metric].across ? '' : ' Абсолютная величина зависит от места и контакта электродов, поэтому разные дни сравнивайте осторожно.'}</div>${D.panel(names)}`;
    wire(); $('#trD').onchange = (e) => { beside = e.target.value; trend(); };
    $$('[data-m]', $('#resBody')).forEach((b) => (b.onclick = E.guard(async () => { const r = rows.find((x) => x.session === b.dataset.m); if (await D.form(D.day(r.started), r.session, names[r.session])) trend(); })));
    $('#trG').onchange = (e) => { grp = e.target.value; metric = null; trend(); }; $('#trM').onchange = (e) => { metric = e.target.value; trend(); };
    $$('[data-o]', $('#resBody')).forEach((b) => (b.onclick = () => { sel = b.dataset.o; tab = 'report'; draw(); }));
    charts.redraw = () => { const cv = $('#trCv'); if (!cv || !v.length) return;
      const n = VZ.trend(cv, v.map((r) => ({ t: r.started, y: r.metrics[metric], dim: r.verdict.level === 'insufficient', label: `${r.title}, ${when(r.started)}` })), { unit: U(rows[0], H.info[metric].unit), open: (i) => { sel = v[i].session; tab = 'report'; draw(); } });
      $('#trNorm').textContent = n ? `личная норма сейчас: ${nf(n.lo)}…${nf(n.hi)}, середина ${nf(n.mid)}` : 'личная норма появится после трёх пригодных записей';
      const dy = $('#trDy'); if (!dy) return; const at = st.map((e, i) => i).filter((i) => st[i][beside] != null), dv = at.map((i) => st[i][beside]);
      CH.lines(dy, [{ x: at.map((i) => i + 1), y: dv, color: E.css('--c2'), width: .01, dots: true }], { xmin: v.length > 1 ? 1 : 0, xmax: v.length > 1 ? v.length : 2, xticks: Math.max(1, Math.min(10, v.length - 1)), ymin: beside === 'feel' ? 1 : 0, ymax: beside === 'feel' ? 5 : Math.max(...dv, 1) * 1.15, yticks: beside === 'feel' ? 4 : 3, yfmt: (q) => nf(q, 1) }); };
    requestAnimationFrame(charts.redraw);
  }

  // ---------- участники ----------
  async function people() {
    const my = ++seq, all = (await E.guides()).guides, ps = (await E.findProtocol()).filter((p) => all[p.id]);
    const d = await E.api('/api/people/compare?protocol=' + protoSel); if (my !== seq || tab !== 'people') return;
    // сравнимы только одинаковые: протокол, методика, схема, вид источника
    const G = {}; d.people.forEach((p) => p.results.filter((r) => Object.keys(r.metrics).length && r.verdict.level !== 'insufficient').forEach((r) => ((G[gkey(r)] ||= {})[p.id] ||= []).push(r)));
    const med = (a) => { const s = a.filter((x) => x != null).sort((x, y) => x - y); return s.length ? (s[(s.length - 1) >> 1] + s[s.length >> 1]) / 2 : null; };
    const pp = [];
    $('#resBody').innerHTML = `<div class="rep-tools"><label class="sel"><span>Эксперимент</span><select id="cpP">${ps.map((p) => `<option value="${p.id}" ${p.id === protoSel ? 'selected' : ''}>${E.esc(p.title)}</option>`).join('')}</select></label></div>
      ${Object.entries(G).map(([k, by]) => { const r0 = Object.values(by)[0][0], ms = Object.keys(d.info).filter((m) => d.info[m].across && Object.values(by).flat().some((r) => r.metrics[m] != null)).slice(0, 6), who = d.people.filter((p) => by[p.id]);
        const main = r0.main;
        return `<div class="panel auto"><div class="panel-t"><span>${E.esc(r0.title)}: ${E.esc(mname(r0.montage))}</span><span class="mut">${E.kindLabel(r0.source_kind)}, версия методики ${r0.version}</span></div>
          <canvas class="ppl" data-pp="${pp.push({ who: who.map((p) => ({ name: p.name, v: by[p.id].filter((r) => r.metrics[main] != null).map((r) => ({ y: r.metrics[main], label: when(r.started) })) })).filter((p) => p.v.length), label: d.info[main].label + (d.info[main].unit ? ', ' + d.info[main].unit : '') }) - 1}" style="height:${who.length * 4.2 + 3.4}rem" role="img" aria-label="${E.esc(d.info[main].label)} по участникам"></canvas><div class="lgd"><span>точка — запись, черта — среднее, полоса — его 95 % интервал (от трёх записей)</span></div>
          ${table(['Участник', 'Записей', ...ms.map((m) => d.info[m].label + (d.info[m].unit ? ', ' + d.info[m].unit : ''))], who.map((p) => ({ c: [E.who(p.name), by[p.id].length, ...ms.map((m) => nf(med(by[p.id].map((r) => r.metrics[m]))))] })))}</div>`; }).join('') || E.empty('head', 'Сравнивать пока нечего', 'Нужны пригодные записи этого эксперимента хотя бы у одного участника.', null, ['К экспериментам', 'experiments'])}
      <div class="mut">Разница между людьми зависит от строения головы, контакта электродов и состояния. Она не говорит о здоровье, способностях или характере. Записи участников для обучения моделей не объединяются.</div>`;
    charts.redraw = () => $$('[data-pp]', $('#resBody')).forEach((cv) => VZ.people(cv, pp[+cv.dataset.pp].who, pp[+cv.dataset.pp])); requestAnimationFrame(charts.redraw);
    $('#cpP').onchange = (e) => { protoSel = e.target.value; people(); };
  }

  E.on('view', (v) => { if (v === 'results') E.guard(load)(!!E._resDirty || !H).then(() => (E._resDirty = false)); });
  E.on('report_image', (m) => { const n = $('#rpImg'); if (n && m.session === sel && n.textContent === WAIT) n.textContent = ''; });
  E.on('recording_saved', () => { E._resDirty = true; });
  E.on('profile', () => { H = null; sel = null; grp = null; E.compareReset(); ['#imgModal', '#dyModal'].forEach((q) => $(q) && $(q).remove()); if (E.view === 'results') E.guard(load)(true); });
  E.on('theme', () => { if (E.view === 'results' && charts.redraw) charts.redraw(); });
  window.addEventListener('resize', () => { if (E.view === 'results' && charts.redraw) charts.redraw(); });
})();
