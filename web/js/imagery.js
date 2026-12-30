// Экран «Образы»: распознанная фигура или предмет, вероятности, история; слепая проверка в реальном времени; контроль.
// Это классификация известных образов, а не генерация изображения из ЭЭГ.
(function () {
  const E = EEG;
  let tab = new URLSearchParams(location.search).get('tab') || 'live', models = [], activeId = null, meta = null, cmap = {}, hist = [], cur = { cls: null, n: 0 }, shown = null, lastP = null;
  let trials = [], summary = null, lastChecks = [], controls = [], ctlPicked = new Set(), ctlRes = [];

  const pct = (v) => (v == null || v !== v ? '—' : (v * 100).toFixed(0) + '%');
  const isIm = (m) => m && m.paradigm === 'imagery';
  async function ensureLib() {
    if (!E.protocols) E.protocols = await E.api('/api/experiments');
    cmap = {};
    E.protocols.shapes.forEach((s) => (cmap[s.id] = { label: s.label, glyph: s.id }));
    E.protocols.protocols.forEach((p) => p.classes.forEach((c) => { cmap[c.id] = { label: c.label, glyph: c.glyph || c.id }; }));
    cmap.none = { label: 'Покой', glyph: '' };
  }
  const nm = (c) => (cmap[c] || {}).label || c;
  const gl = (c, cls = '') => (cmap[c] && cmap[c].glyph ? E.glyph(cmap[c].glyph, cls) : '');
  const shapesOf = () => (meta ? (meta.shape_classes || meta.classes.filter((c) => c !== 'none')) : []);
  const thr = () => (meta && meta.confidence_threshold) || 0.6;

  async function load() {
    await ensureLib();
    const r = await E.api('/api/models'); activeId = r.active;
    models = r.models.filter((m) => m.paradigm === 'imagery' && m.task_kind === 'imagery');
    $('#imModel').innerHTML = '<option value="">Не выбрана</option>' + models.map((m) => `<option value="${m.id}" ${activeId === m.id ? 'selected' : ''}>${E.esc(m.algorithm_name)} · ${(m.balanced_accuracy * 100).toFixed(0)}% · ${m.classes.filter((c) => c !== 'none').map(nm).join(', ')} · ${E.esc(m.label)}</option>`).join('');
    await E.refresh(); meta = E.state.model && isIm(E.state.model) ? E.state.model : null;
    const synth = (meta && meta.label === 'СИНТЕТИКА') || (E.state.source && E.state.source.simulated);
    $('#imSynth').classList.toggle('hidden', !synth);
    lastChecks = (await E.api('/api/imagery/checks')).checks;
    if (tab === 'control') await loadControl();
    render();
  }
  $$('#imTabs .tab').forEach((x) => x.classList.toggle('on', x.dataset.t === tab));
  $('#imModel').onchange = E.guard(async (e) => { await E.api('/api/model/load', { id: e.target.value || null }); hist = []; cur = { cls: null, n: 0 }; shown = null; lastP = null; await load(); });
  $$('#imTabs .tab').forEach((b) => (b.onclick = () => { tab = b.dataset.t; $$('#imTabs .tab').forEach((x) => x.classList.toggle('on', x === b)); E.guard(load)(); }));

  function render() {
    if (!meta && tab !== 'control') {
      $('#imBody').innerHTML = models.length ? E.empty('shapes', 'Выберите модель', 'Модель выбирается справа вверху: она будет различать заданные образы.') : E.empty('shapes', 'Пока нет моделей образов', 'Нужны две записи из категории «Мысленные образы» и обучение на них.', ['Запишите эксперимент «Мысленные образы» дважды', 'Обучите модель в разделе «Модели»', 'Вернитесь сюда'], ['К экспериментам', 'experiments']); return;
    }
    if (tab === 'live') renderLive(); else if (tab === 'check') renderCheck(); else renderControl();
  }

  // ---------- распознавание ----------
  function renderLive() {
    $('#imBody').innerHTML = `<div class="im-live">
      <div class="panel im-main"><div class="panel-t"><span>Распознаётся сейчас</span><span class="mut" id="imMs"></span></div>
        <div class="im-stage"><div id="imBig" class="im-big"></div><div id="imName" class="im-name none">Нет уверенного распознавания</div></div>
        <div id="imBars" class="ctl-bars"></div>
        <div class="mut im-foot">Порог уверенности ${pct(thr())} · классификация известных образов, не генерация изображения · реальная эффективность не проверена</div></div>
      <div class="panel im-hist"><div class="panel-t"><span>История</span><button class="btn ghost sm" id="imClr">Очистить</button></div><div id="imHist" class="im-histlist"></div></div></div>`;
    $('#imClr').onclick = () => { hist = []; drawHist(); };
    drawLive(lastP); drawHist(); stale();
  }
  function drawLive(m) {
    const big = $('#imBig'); if (!big) return;
    const order = m ? Object.entries(m.proba).sort((a, b) => b[1] - a[1]) : shapesOf().concat(['none']).map((c) => [c, 0]);
    const top = m ? m.top : null, conf = m ? m.proba[top] : 0;
    const ok = !!m && top !== 'none' && conf >= thr();
    cur = ok ? (cur.cls === top ? { cls: top, n: cur.n + 1 } : { cls: top, n: 1 }) : { cls: null, n: 0 };
    const stable = cur.n >= 2;  // два одинаковых уверенных решения подряд
    if (stable && shown !== top) { shown = top; hist.unshift({ t: Date.now(), cls: top, conf }); hist = hist.slice(0, 60); drawHist(); }
    if (!ok) { if (shown !== null && !cur.cls) shown = null; }
    const showCls = stable ? top : null;
    big.innerHTML = showCls ? gl(showCls) : '';
    const name = $('#imName'); name.textContent = showCls ? nm(showCls) : 'Нет уверенного распознавания'; name.className = 'im-name' + (showCls ? '' : ' none');
    $('#imMs').textContent = m ? `расчёт ${m.ms} мс` : '';
    $('#imBars').innerHTML = order.map(([c, p]) => `<div class="pbar im"><span class="pn">${gl(c, 'sm')}${E.esc(nm(c))}</span><div class="track"><i style="width:${(p * 100).toFixed(0)}%;${c === showCls ? '' : 'opacity:.45'}"></i></div><span>${(p * 100).toFixed(0)}%</span></div>`).join('');
  }
  function drawHist() {
    const box = $('#imHist'); if (!box) return;
    box.innerHTML = hist.length ? hist.map((h) => `<div class="hrow">${gl(h.cls, 'sm')}<span class="hn">${E.esc(nm(h.cls))}</span><span class="mut">${pct(h.conf)}</span><span class="mut">${new Date(h.t).toLocaleTimeString('ru-RU')}</span></div>`).join('') : '<div class="mut" style="padding:.8rem">Пока нет распознанных образов</div>';
  }
  E.on('prediction', (m) => {
    if (!meta || !isIm(E.state && E.state.model)) return;
    lastP = m; if (E.view === 'imagery' && tab === 'live') drawLive(m);
  });

  function stale() {
    const s = E.state; if (!s || !meta || E.view !== 'imagery' || tab !== 'live' || !$('#imName')) return;
    const why = !s.live ? 'Нет сигнала' : s.model_mismatch ? 'Модель не подходит: ' + s.model_mismatch : '';
    if (!why) return;
    lastP = null; cur = { cls: null, n: 0 }; shown = null; drawLive(null); $('#imName').textContent = why;
  }
  E.on('stream', stale); E.on('state', stale);

  // ---------- слепая проверка ----------
  function renderCheck() {
    const cands = E.protocols.protocols.filter((p) => p.category === 'imagery' && p.task_kind === 'imagery' && !p.blocked
      && JSON.stringify(p.classes.map((c) => c.id).sort()) === JSON.stringify(shapesOf().slice().sort()));
    const running = E.state && E.state.imagery_check;
    $('#imBody').innerHTML = `<div class="im-check">
      <div class="panel"><div class="panel-t"><span>Проверка в реальном времени</span></div>
        <div class="im-form">
          <label class="sel"><span>Протокол</span><select id="chP">${cands.length ? cands.map((p) => `<option value="${p.id}">${E.esc(p.title)}</option>`).join('') : '<option value="">нет протокола с такими образами</option>'}</select></label>
          <label class="sel"><span>Повторений на образ</span><input class="num" id="chN" type="number" min="3" max="40" value="8"></label>
          <button class="btn" id="chGo" ${cands.length && !running ? '' : 'disabled'}>${icon('play')}<span>Начать проверку</span></button>
          <div class="mut">Во время испытания участнику не показываются ни распознавание, ни ответ. Результат раскрывается после интервала представления. Модель не дообучается.</div>
        </div>
        <div id="chPrev" class="im-prev"></div></div>
      <div class="panel"><div class="panel-t"><span>Испытания</span><span class="mut" id="chSum"></span></div><div id="chRows" class="im-rows"></div><canvas id="chCm" class="im-cm hidden"></canvas></div></div>`;
    $('#chGo').onclick = E.guard(async () => {
      const p = cands.find((x) => x.id === $('#chP').value); if (!p) return;
      trials = []; summary = null;
      await E.cue.prepare(p); const fl = E.cue.on;
      await E.api('/api/experiments/start', { id: p.id, overrides: { trials_per_class: +$('#chN').value, ...(fl ? { voice_cues: true } : {}) }, record: true, realtime_check: true });
      await E.refresh(); E.openRun(p, fl); drawTrials();
    });
    $('#chPrev').innerHTML = lastChecks.length ? '<div class="mut" style="margin:.6rem 0 .2rem">Прошлые проверки</div>' + lastChecks.slice(0, 6).map((c) => `<div class="hrow"><span class="hn">${new Date(c.saved * 1000).toLocaleString('ru-RU', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' })}</span><span class="mut">${c.correct}/${c.n_trials} · шанс ${pct(c.chance)}</span>${c.synthetic ? '<span class="tag sim">синтетика</span>' : ''}</div>`).join('') : '';
    drawTrials();
  }
  function drawTrials() {
    const rows = $('#chRows'); if (!rows) return;
    rows.innerHTML = trials.length ? trials.slice().reverse().map((t) => {
      const tag = t.abstained || (!t.confident && t.predicted) ? 'отказ' : (t.confident ? pct(Math.max(...Object.values(t.proba || {}))) : '—');
      const verdict = t.predicted == null ? 'нет окон' : (t.abstained ? (t.correct ? 'argmax верно' : 'argmax неверно') : (t.correct ? 'верно' : 'неверно'));
      return `<div class="hrow">${gl(t.target, 'sm')}<span class="hn">${E.esc(nm(t.target))} → ${t.predicted ? E.esc(nm(t.predicted)) : '—'}</span><span class="mut">${tag}</span><b class="${t.correct ? 'ok' : 'bad'}">${verdict}</b></div>`;
    }).join('') : '<div class="mut" style="padding:.8rem">Испытаний пока нет</div>';
    const s = summary || (trials.length ? null : null);
    $('#chSum').textContent = summary
      ? `принуд. ${summary.correct_forced ?? summary.correct}/${summary.forced_decisions ?? summary.n_trials} (${pct(summary.forced_accuracy ?? summary.accuracy)}) · уверено ${summary.correct_confident ?? 0}/${summary.confident_decisions ?? summary.confident_trials ?? 0}${summary.confident_accuracy != null ? ' (' + pct(summary.confident_accuracy) + ')' : ''} · отказ ${summary.abstentions ?? 0} · шанс ${pct(summary.chance)}${summary.synthetic ? ' · синтетика' : ''}`
      : (trials.length ? `${trials.filter((t) => t.correct).length} из ${trials.length}` : '');
    const cv = $('#chCm');
    if (summary && summary.confusion && summary.confusion.classes.length > 1) { cv.classList.remove('hidden'); CH.confusion(cv, summary.confusion.matrix, summary.confusion.classes.map(nm)); } else if (cv) cv.classList.add('hidden');
  }
  E.on('imagery_trial', (t) => { trials.push(t); summary = null; if (E.view === 'imagery' && tab === 'check') drawTrials(); });
  E.on('imagery_check_done', (m) => { summary = m.summary; trials = m.trials || trials; E.guard(async () => { lastChecks = (await E.api('/api/imagery/checks')).checks; await E.refresh(); if (E.view === 'imagery' && tab === 'check') renderCheck(); })(); });

  // ---------- контроль ----------
  async function loadControl() {
    const ss = (await E.api('/api/sessions')).sessions.filter((s) => s.status === 'done' && s.experiment && s.experiment.task_kind === 'control');
    controls = meta ? ss.filter((s) => JSON.stringify((s.experiment.classes || []).slice().sort()) === JSON.stringify(shapesOf().slice().sort())) : ss;
    ctlRes = meta ? (await E.api('/api/models/' + meta.id + '/control')).checks : [];
  }
  function renderControl() {
    if (!meta) { $('#imBody').innerHTML = E.empty('shapes', 'Выберите модель', 'Модель выбирается справа вверху.'); return; }
    $('#imBody').innerHTML = `<div class="im-check"><div class="panel"><div class="panel-t"><span>Контрольные записи</span><span class="mut">те же подсказки, представление не требовалось</span></div>
      <div class="train-list" id="ctlList">${controls.length ? controls.map((s) => `<label class="check"><input type="checkbox" data-id="${s.id}" ${ctlPicked.has(s.id) ? 'checked' : ''}><span style="flex:1">${E.esc(s.title)}<br><span class="mut">${new Date(s.started * 1000).toLocaleString('ru-RU', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' })} · ${E.fmtDur((s.n_samples || 0) / s.fs)}</span></span><span class="tag ${s.source_kind === 'simulator' ? 'sim' : ''}">${E.kindLabel(s.source_kind)}</span></label>`).join('') : '<div class="mut" style="padding:.8rem">Нет контрольных записей с такими образами. Проведите «Контроль: подсказки без представления».</div>'}</div>
      <div style="padding:.6rem 1rem 1rem"><button class="btn" id="ctlGo" ${ctlPicked.size ? '' : 'disabled'}>${icon('check')}<span>Проверить модель на контроле</span></button></div></div>
      <div class="panel"><div class="panel-t"><span>Результаты контроля</span></div><div class="im-rows">${ctlRes.length ? ctlRes.slice().reverse().map((r) => `<div class="ctlres"><div class="kpis3"><div><b>${pct(r.balanced_accuracy)}</b><span>точность · шанс ${pct(r.chance)}</span></div><div><b>${r.permutation.p_value == null ? '—' : r.permutation.p_value.toFixed(3)}</b><span>p перестановок</span></div><div><b>${r.trial_level.n_trials}</b><span>испытаний</span></div></div><div class="${r.permutation.p_value != null && r.permutation.p_value < 0.05 ? 'bad' : 'ok'}">${E.esc(r.verdict)}</div>${r.label === 'СИНТЕТИКА' ? '<span class="tag sim">синтетика</span>' : ''}</div>`).join('') : '<div class="mut" style="padding:.8rem">Проверок пока нет</div>'}</div></div></div>`;
    $$('#ctlList input').forEach((i) => (i.onchange = () => { i.checked ? ctlPicked.add(i.dataset.id) : ctlPicked.delete(i.dataset.id); $('#ctlGo').disabled = !ctlPicked.size; }));
    $('#ctlGo').onclick = E.guard(async () => { $('#ctlGo').disabled = true; await E.api('/api/models/' + meta.id + '/control', { sessions: [...ctlPicked] }); await loadControl(); renderControl(); });
  }

  E.on('view', (v) => { if (v === 'imagery') E.guard(load)(); });
  E.on('profile', () => { hist = []; trials = []; summary = null; cur = { cls: null, n: 0 }; shown = null; lastP = null; ctlPicked = new Set(); meta = null; if (E.view === 'imagery') E.guard(load)(); });
  E.on('theme', () => { if (E.view === 'imagery' && tab === 'check') drawTrials(); });
  window.addEventListener('resize', () => { if (E.view === 'imagery' && tab === 'check') drawTrials(); });
})();
