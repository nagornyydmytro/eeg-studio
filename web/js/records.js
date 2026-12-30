// Экран «Записи»: история, просмотр сигнала, спектрограмма, сравнение, replay, экспорт, удаление.
(function () {
  const E = EEG;
  let list = [], sel = null, cmp = null, info = null, viz = null;
  const PANELS = [['signal', 'l'], ['env', 'm'], ['rr', 'm'], ['quality', 's'], ['spec', 'm']].map(([id, size]) => ({ id, size }));

  async function load() {
    list = (await E.api('/api/sessions')).sessions;
    const types = [...new Set(list.map((s) => s.experiment && s.experiment.title).filter(Boolean))];
    const cur = $('#recType').value;
    $('#recType').innerHTML = '<option value="">Все</option>' + types.map((t) => `<option ${t === cur ? 'selected' : ''}>${E.esc(t)}</option>`).join('');
    if (!sel && list.length) { sel = list[0].id; open(); }  // по умолчанию — самая свежая запись
    if (!list.length) $('#recView').innerHTML = E.empty('clock', 'Записей пока нет', 'Запустите эксперимент с записью — результат появится здесь.', null, ['К экспериментам', 'experiments']);
    render();
  }
  E.openRecord = (id) => { sel = id; E.show('records'); E.guard(load)().then(() => open()); };
  function filtered() {
    const t = $('#recType').value, d = +$('#recDate').value, k = $('#recKind').value, now = Date.now() / 1000;
    return list.filter((s) => (!t || (s.experiment && s.experiment.title === t)) && (!d || now - s.started < d * 86400) && (!k || s.source_kind === k));
  }
  function render() {
    const items = filtered();
    $('#recList').innerHTML = items.length ? items.map((s) => `<button class="rec-item ${sel === s.id ? 'sel' : ''} ${cmp === s.id ? 'cmp' : ''}" data-id="${s.id}">
      <div class="t">${E.esc(s.title || 'Запись')}</div>
      <div class="s"><span>${new Date(s.started * 1000).toLocaleString('ru-RU', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' })}</span><span>${E.fmtDur((s.n_samples || 0) / s.fs)}</span>
      <span class="tag ${s.source_kind === 'simulator' ? 'sim' : ''}">${E.kindLabel(s.source_kind)}</span>${s.status !== 'done' ? '<span class="tag">не завершена</span>' : ''}</div></button>`).join('') : '<div class="empty">Записей пока нет.<br>Запустите эксперимент или нажмите «Запись» на экране «Сигнал».</div>';
    $$('#recList .rec-item').forEach((b) => (b.onclick = (ev) => { if (ev.ctrlKey && sel && b.dataset.id !== sel) { cmp = b.dataset.id; showCompare(); } else { sel = b.dataset.id; cmp = null; open(); render(); } }));
  }
  ['recType', 'recDate', 'recKind'].forEach((id) => ($('#' + id).onchange = render));

  async function open() {
    const id = sel;
    info = null; $('#recView').innerHTML = '<div class="empty">Открываю запись…</div>';
    let got;
    try { got = await E.api('/api/sessions/' + id); } catch (e) { if (id === sel) openFailed(e); return; }
    if (id !== sel) return;  // пока запись читалась, выбрали другую
    info = got; const m = info.meta;
    $('#recView').innerHTML = `<div class="rv-head"><div><h2>${E.esc(m.title || 'Запись')}</h2><div class="mut">${E.kindLabel(m.source_kind)} · ${E.esc(m.source_name || '')} · ${+m.fs} Гц · ${E.esc([...new Set(m.positions || [])].join(', '))}</div></div>
      <div style="display:flex;gap:.5rem">${m.status && !['done', 'recovered_incomplete'].includes(m.status) ? recoverBtn() : ''}<button class="btn" id="rvLab">${icon('eye')}<span>Исследовать</span></button><button class="btn ghost" id="rvPlay">${icon('replay')}<span>Воспроизвести</span></button><details class="mnu" id="rvMenu"><summary class="btn ghost">${icon('download')}<span>Сохранить</span></summary><div class="mnu-b">${[['csv', 'CSV'], ['edf', 'EDF+'], ['brainvision', 'BrainVision'], ['bids', 'BIDS']].map(([k, t]) => `<button data-fmt="${k}">${t}</button>`).join('')}</div></details><button class="icon-btn" id="rvDel" title="Удалить запись" aria-label="Удалить запись">${icon('trash')}</button></div></div>
      <div class="rv-viz" id="rvViz"></div>`;
    $('#rvPlay').onclick = E.guard(async () => { await E.api('/api/source', { kind: 'replay', session_id: sel }); await E.refresh(); E.show('signal'); E.toast('Воспроизведение записи'); });
    $$('#rvMenu [data-fmt]').forEach((q) => (q.onclick = E.guard(async () => { const f = q.dataset.fmt, r = await E.api(`/api/sessions/${id}/export?format=${f}`); const b = await r.blob(); const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = `${id}.${f === 'csv' || f === 'edf' ? f : f + '.zip'}`; a.click(); })));
    $('#rvDel').onclick = () => confirmDelete(); wireRecover();
    $('#rvLab').onclick = () => E.openExplorer(id);
    if (viz) viz.close();
    viz = new VZ.Explorer($('#rvViz'), { panels: PANELS, onCh: (c) => (E.selCh = c) }); viz.open(id);
  }
  // повреждённая или прерванная запись: причина, восстановление и удаление именно этой записи
  function openFailed(e) {
    const s = list.find((x) => x.id === sel) || {};
    $('#recView').innerHTML = `<div class="rv-head"><div><h2>${E.esc(s.title || 'Запись')}</h2><div class="mut">${E.esc(e.message)}</div></div><div style="display:flex;gap:.5rem">${recoverBtn()}<button class="btn ghost" id="rvDel">${icon('trash')}<span>Удалить</span></button></div></div>`;
    $('#rvDel').onclick = () => confirmDelete(); wireRecover();
  }
  const recoverBtn = () => `<button class="btn ghost" id="rvFix">${icon('check')}<span>Восстановить</span></button>`;
  function wireRecover() {
    const b = $('#rvFix'); if (!b) return;
    b.onclick = E.guard(async () => { const id = sel; await E.api(`/api/sessions/${id}/recover`, {}); E.toast('Восстановлены все подтверждённые данные'); await load(); if (sel === id) open(); });
  }
  function confirmDelete() {
    const id = sel, rec = list.find((x) => x.id === id) || {};
    const c = $('#confirmCard'); $('#confirmModal').classList.remove('hidden');
    c.innerHTML = `<h3 style="margin:0 0 .6rem">Удалить запись?</h3><p><b>${E.esc(rec.title || 'Запись')}</b>${rec.started ? ' · ' + new Date(rec.started * 1000).toLocaleString('ru-RU') : ''}</p><p class="mut">Исходный сигнал и метки будут удалены без восстановления.</p><div class="mc-actions" style="margin-top:1rem"><button class="btn ghost" id="cNo">Отмена</button><button class="btn danger" id="cYes">Удалить</button></div>`;
    $('#cNo').onclick = () => $('#confirmModal').classList.add('hidden');
    $('#cYes').onclick = E.guard(async () => { await E.api('/api/sessions/' + id, undefined, 'DELETE'); $('#confirmModal').classList.add('hidden'); sel = null; $('#recView').innerHTML = '<div class="empty">Выберите запись</div>'; await load(); });
  }
  async function showCompare() {
    const [a, b] = await Promise.all([E.api(`/api/sessions/${sel}/bands`), E.api(`/api/sessions/${cmp}/bands`)]);
    const A = list.find((s) => s.id === sel), B = list.find((s) => s.id === cmp);
    $('#recView').innerHTML = `<div class="rv-head"><div><h2>Сравнение записей</h2><div class="mut">Доля мощности по диапазонам, среднее по каналам</div></div><button class="btn ghost" id="cmpBack">Назад</button></div>
      <div class="rv-body" style="grid-template-rows:1fr auto"><div class="rv-sig"><canvas id="cmpCv"></canvas></div><div class="mut">${E.esc(A.title)} (${E.kindLabel(A.source_kind)}) — слева, ${E.esc(B.title)} (${E.kindLabel(B.source_kind)}) — справа.${A.source_kind !== B.source_kind ? ' Источники разные: сравнивайте осторожно.' : ''}</div></div>`;
    $('#cmpBack').onclick = () => { cmp = null; open(); };
    const bands = ['delta', 'theta', 'alpha', 'beta', 'gamma'], mean = (arr) => arr.reduce((x, y) => x + y, 0) / (arr.length || 1);
    const cv = $('#cmpCv'), { g, w, h, dpr } = CH.fit(cv); g.clearRect(0, 0, w, h);
    const gw = (w - 60 * dpr) / bands.length; const mx = Math.max(...bands.flatMap((k) => [mean(a.bands[k] || []), mean(b.bands[k] || [])]), .01);
    bands.forEach((k, i) => {
      [[a, 0], [b, 1]].forEach(([s, j]) => { const v = mean(s.bands[k] || []); const bh = (v / mx) * (h - 60 * dpr), x = 40 * dpr + gw * i + gw * (0.12 + j * 0.38), bw = gw * 0.34;
        g.fillStyle = E.bandColor(k); g.globalAlpha = j ? 0.45 : 1; g.beginPath(); g.roundRect(x, h - 34 * dpr - bh, bw, bh, 6 * dpr); g.fill(); g.globalAlpha = 1;
        g.fillStyle = E.css('--tx2'); g.font = `${11 * dpr}px ${getComputedStyle(document.body).fontFamily}`; g.textAlign = 'center'; g.fillText(Math.round(v * 100) + '%', x + bw / 2, h - 38 * dpr - bh); });
      g.fillStyle = E.css('--tx'); g.textAlign = 'center'; g.font = `${12 * dpr}px ${getComputedStyle(document.body).fontFamily}`; g.fillText({ delta: 'дельта', theta: 'тета', alpha: 'альфа', beta: 'бета', gamma: 'гамма' }[k], 40 * dpr + gw * (i + .5), h - 12 * dpr);
    });
  }
  E.reloadRecords = () => { sel = null; cmp = null; info = null; $('#recView').innerHTML = '' + E.empty('clock', 'Выберите запись', 'Слева список записей: откройте любую, чтобы увидеть сигнал и метки.') + ''; return load(); };
  E.on('view', (v) => { if (v === 'records') E.guard(load)(); });
  E.on('recording_saved', () => { if (E.view === 'records') E.guard(load)(); });
  E.on('profile', () => E.guard(E.reloadRecords)());
  E.on('theme', () => viz && viz.redraw());
})();
