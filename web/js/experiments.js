// Экран «Эксперименты»: плитки протоколов, карточка запуска, полноэкранный режим эксперимента.
(function () {
  const E = EEG;
  const Q = new URLSearchParams(location.search);
  let guides = {}, data = null, cat = Q.get('cat') || 'basic', cur = null;
  const CAT_COLOR = { basic: '--c0', mi: '--c2', mental: '--c1', reactive: '--c4', passive: '--c5', imagery: '--c3', bio: '--c5', cog: '--c2' };

  async function load() {
    [data, guides] = await Promise.all([E.api('/api/experiments'), E.guides().then((g) => g.guides)]); E.posXY = data.positions; E.protocols = data;
    $('#expTabs').innerHTML = data.categories.filter((c) => c.id !== 'nf').map((c) => `<button class="tab ${c.id === cat ? 'on' : ''}" data-c="${c.id}">${c.title}</button>`).join('');
    $$('#expTabs .tab').forEach((b) => (b.onclick = () => { cat = b.dataset.c; $('#expFind').value = ''; load2(); }));
    load2();
    const cardQ = Q.get('card');  // параметры страницы нужны для воспроизводимых скриншотов приёмки
    if (cardQ && !load.done) { load.done = true; if (cardQ === 'custom') openBuilder(); else if (data.protocols.some((x) => x.id === cardQ)) E.guard(openCard)(cardQ); }
  }
  // сколько продлится запись: с голосом этапы длиннее ровно на место команды
  const recordS = (p, g) => { const t = g && g.timing; return !t ? p.duration_s : t.voice_s != null && (E.cue.on || p.continuous) ? t.voice_s : t.record_s; };
  function art(p) {
    const g = guides[p.id]; if (g && g.montages.length) return E.fig.body(g.montages[0]);  // куда ставят электроды: то же изображение, что на главной и в карточке
    const rnd = CH.rng(CH.hash(p.id)); const col = `var(${CAT_COLOR[p.category] || '--c0'})`; let s = '';
    for (let k = 0; k < 4; k++) {
      let d = `M0 ${40 + k * 18}`; const amp = 5 + rnd() * 12, fr = 0.03 + rnd() * 0.06, ph = rnd() * 6;
      for (let x = 0; x <= 320; x += 4) d += ` L${x} ${(40 + k * 18 + Math.sin(x * fr + ph) * amp * (0.6 + 0.4 * Math.sin(x * 0.02 + k)) + (rnd() - .5) * 3).toFixed(1)}`;
      s += `<path d="${d}" fill="none" stroke="${col}" stroke-width="${1.4 - k * 0.2}" opacity="${0.95 - k * 0.2}"/>`;
    }
    return `<svg viewBox="0 0 320 130" preserveAspectRatio="xMidYMid slice">${s}</svg>`;
  }
  // что понадобится: по этому и выбирают опыт. Схема та же, что на картинке и первой в карточке
  const need = (p) => { const g = guides[p.id], m = g && g.montages[0]; return m ? `<div class="need"><span>${E.plural(m.n_electrodes, 'электрод', 'электрода', 'электродов')}</span><span>подготовка ${Math.round(m.prep_min)} мин</span></div>` : ''; };
  function load2() {
    const q = $('#expFind').value.trim().toLowerCase(), tr = (window.EEG_I18N && EEG_I18N.tr) || ((s) => s);
    $$('#expTabs .tab').forEach((b) => b.classList.toggle('on', !q && b.dataset.c === cat));
    const hit = (p) => { const s = [p.title, p.summary, guides[p.id].signal_title, ...p.classes.map((c) => c.label)].join(' '); return (s + ' ' + tr(p.title) + ' ' + tr(p.summary)).toLowerCase().includes(q); };
    const list = data.protocols.filter(q ? hit : (p) => p.category === cat);
    $('#expGrid').innerHTML = !list.length ? E.empty('flask', 'Ничего не нашлось', 'Попробуйте другое слово: например, «альфа», «мышцы» или «пульс».') : list.map((p) => `<button class="tile ${p.blocked ? 'locked' : ''}" data-id="${p.id}">
      <div class="art">${art(p)}<span class="dur">${p.blocked ? icon('lock') + ' заблокирован' : p.staged ? `${guides[p.id].timing.stages.length} этапа` : E.fmtDur(recordS(p, guides[p.id]))}</span></div>
      <div class="meta"><div class="t">${E.esc(p.title)}</div><div class="s">${E.esc(p.summary)}</div>${need(p)}</div></button>`).join('');
    if (!q && cat === 'imagery') $('#expGrid').insertAdjacentHTML('beforeend', `<button class="tile" id="customTile"><div class="art"><div class="custom-art">${icon('shapes')}</div><span class="dur">настройка</span></div>
      <div class="meta"><div class="t">Свой эксперимент</div><div class="s">Выбор образов, числа классов, длительности и повторений.</div></div></button>`);
    $$('#expGrid .tile[data-id]').forEach((b) => (b.onclick = () => E.guard(openCard)(b.dataset.id)));
    const ct = $('#customTile'); if (ct) ct.onclick = openBuilder;
  }

  $('#expFind').oninput = () => data && load2();

  const IM_FLOW = (p) => `подсказка ${p.show_s} с → пауза ~${p.delay_s} с → представление ${p.cue_s} с → отдых ~${p.rest_s} с`;
  const kindTag = (k) => ({ control: 'контроль: без представления', perception: 'реальный просмотр', mixed: 'восприятие и представление' }[k] || '');
  const chips = (p) => p.classes.map((c) => `<span class="gchip">${p.category === 'imagery' ? EEG.glyph(EEG.glyphOf(c)) : ''}${E.esc(c.label)}</span>`).join('');
  async function ensurePositions(rec) {  // рекомендуемые электроды: ставим только по запросу и только вне записи
    const cur = (E.state && E.state.positions) || [];
    if (rec.length === cur.length && rec.every((x, i) => x === cur[i])) return;
    await E.api('/api/positions', { positions: rec });
    await E.refresh();
  }
  function openBuilder() {
    const groups = data.shape_groups;
    $('#expModalCard').classList.remove('wiz');
    $('#expModalCard').innerHTML = `<div class="mc-art">${headSvg(data.imagery_positions)}</div><div class="mc-body">
      <div style="display:flex;justify-content:space-between;align-items:start"><h2>Свой эксперимент</h2><button class="icon-btn" id="mcClose">${icon('x')}</button></div>
      <p class="mut">Выберите от 2 до 8 образов. Порядок испытаний случайный и сбалансированный; во время представления экран одинаков для всех образов.</p>
      ${Object.entries(groups).map(([g, t]) => `<div class="mut" style="margin-top:.4rem">${t}</div><div class="gpick">${data.shapes.filter((s) => s.group === g).map((s) => `<label class="gchip pick"><input type="checkbox" value="${s.id}">${EEG.glyph(s.id)}${E.esc(s.label)}</label>`).join('')}</div>`).join('')}
      <div class="row"><span>Классов (из выбранных, по порядку)</span><input class="num" id="bN" type="number" min="2" max="8" value="2"></div>
      <div class="row"><span>Представление, с</span><input class="num" id="bT" type="number" min="2" max="10" step="0.5" value="4"></div>
      <div class="row"><span>Повторений на образ</span><input class="num" id="bR" type="number" min="5" max="60" value="20"></div>
      <div class="row"><span>Что делает участник</span><select id="bM" class="num" style="width:auto"><option value="imagery">Представляет образ</option><option value="control">Контроль: не представляет</option><option value="perception">Реально смотрит на фигуру</option></select></div>
      <label class="switch"><input type="checkbox" id="bPos" checked><i></i><span>Установить электроды ${data.imagery_positions.join(', ')}</span></label>
      <div class="mut" id="bInfo"></div>
      <div class="mc-actions"><button class="btn" id="mcStart">${icon('play')}<span>Начать</span></button></div></div>`;
    $('#expModal').classList.remove('hidden');
    $('#mcClose').onclick = () => $('#expModal').classList.add('hidden');
    const sel = () => $$('#expModalCard .gpick input:checked').map((i) => i.value);
    const info = () => {
      const ids = sel(), n = Math.min(+$('#bN').value || 2, ids.length || 2);
      const per = +$('#bT').value + 1.5 + 1.2 + 4.0, tot = 8 + n * (+$('#bR').value) * per;
      $('#bInfo').textContent = ids.length < 2 ? 'Выберите минимум два образа' : `${n} классов · ${n * +$('#bR').value} испытаний · около ${E.fmtDur(tot)}`;
      $('#mcStart').disabled = ids.length < 2;
    };
    $$('#expModalCard input, #expModalCard select').forEach((i) => (i.oninput = i.onchange = () => { const ids = sel(); if (ids.length && +$('#bN').value > ids.length) $('#bN').value = Math.max(2, ids.length); info(); }));
    info();
    $('#mcStart').onclick = E.guard(async () => {
      const ids = sel(); if (ids.length < 2) return;
      if ($('#bPos').checked) await ensurePositions(data.imagery_positions);
      const custom = { shapes: ids, n_classes: Math.min(+$('#bN').value, ids.length), task_s: +$('#bT').value, trials_per_class: +$('#bR').value, mode: $('#bM').value };
      await E.cue.prepare(); const fl = E.cue.on;
      await E.api('/api/experiments/start', { id: 'im_custom', custom, record: true, ...(fl ? { overrides: { voice_cues: true } } : {}) });
      $('#expModal').classList.add('hidden'); openRun({ id: 'im_custom', paradigm: 'imagery', classes: custom.shapes.map((i) => ({ id: i, label: (data.shapes.find((s) => s.id === i) || {}).label, glyph: i })), instruction: '' }, fl);
    });
  }

  function headSvg(rec) {
    const R = 100, cx = 120, cy = 120; const set = new Set(rec);
    let s = `<svg viewBox="0 0 240 244"><circle cx="${cx}" cy="${cy}" r="${R + 6}" fill="none" stroke="var(--line-2)" stroke-width="1.5"/>
      <path d="M${cx - 16} ${cy - R - 3} L${cx} ${cy - R - 20} L${cx + 16} ${cy - R - 3}" fill="none" stroke="var(--line-2)" stroke-width="1.5" stroke-linejoin="round"/>
      <path d="M${cx - R} ${cy} H${cx + R} M${cx} ${cy - R} V${cy + R}" stroke="var(--grid)"/>`;
    for (const [n, [x, y]] of Object.entries(E.posXY)) {
      const px = cx + x * R * .96, py = cy - y * R * .96, on = set.has(n);
      s += on ? `<circle cx="${px}" cy="${py}" r="11" fill="none" stroke="var(--tx)" stroke-width="1.6" stroke-dasharray="3 3"/><circle cx="${px}" cy="${py}" r="6" fill="var(--tx)"/><text x="${px}" y="${py + 22}" font-size="9.5" font-weight="600" text-anchor="middle" fill="var(--tx)">${n}</text>`
        : `<circle cx="${px}" cy="${py}" r="3" fill="var(--s3)"/>`;
    }
    return s + '</svg>';
  }

  // весь путь заранее: что будет, сколько займёт и чем кончится. Шаги считает сервер (guides.timing, guides.lamp_path)
  E.pathList = (steps, prepMin) => {
    const all = steps.map((x) => (x.id === 'prep' && prepMin ? { ...x, s: 60 * prepMin } : x));
    return `<ol class="mc-plan">${all.map((x) => `<li><span>${E.esc(x.title)}${x.tasks ? `, заданий ${x.tasks}` : ''}${x.text ? `<small>${E.esc(x.text)}</small>` : ''}</span><b>${E.fmtDur(x.s)}</b></li>`).join('')}<li class="sum"><span>Всего</span><b>≈ ${E.fmtDur(all.reduce((a, x) => a + x.s, 0))}</b></li></ol>`;
  };
  const SCI = (g) => `<details class="adv"><summary>Научное обоснование и ограничения</summary><div class="txt"><p>${E.esc(g.why)}</p><ul>${g.limits.map((x) => `<li>${E.esc(x)}</li>`).join('')}</ul>
      ${g.sources.length ? `<p class="mut">Источники: ${g.sources.map((x) => `<a href="${E.esc(x.url)}" target="_blank" rel="noreferrer">${E.esc(x.title)}</a>`).join('; ')}</p>` : ''}</div></details>
    <details class="adv"><summary>Как проходит и что будет в отчёте</summary><div class="txt"><ol>${g.conduct.map((x) => `<li>${E.esc(x)}</li>`).join('')}</ol><p>${E.esc(g.expect)}</p><p>В отчёте: ${E.esc(g.report)}. Расчёт занимает ${E.esc(g.timing.analysis)}.</p><p class="mut">${E.esc(g.voice.text)}${g.one_montage ? ' ' + E.esc(g.one_montage) : ''}</p><p class="mut">Запись считается пригодной, если:</p><ul>${g.quality.map((x) => `<li>${E.esc(x)}</li>`).join('')}</ul></div></details>
    <details class="adv"><summary>Что уже проверено</summary><div class="txt st-spec"><dt>Программа</dt><dd>${E.esc(g.validation.software)}</dd><dt>Плата</dt><dd>${E.esc(g.validation.hardware)}</dd><dt>Наука</dt><dd>${E.esc(g.validation.science)}</dd></div></details>`;
  async function openCard(id, montage) {
    const p = cur = data.protocols.find((x) => x.id === id), g = guides[id];
    const sim = E.state && E.state.source && E.state.source.simulated; let mi = Math.max(0, g.montages.findIndex((m) => m.id === montage));
    const ne = (m) => `${m.n_electrodes}`;
    $('#expModalCard').classList.remove('wiz');
    $('#expModalCard').innerHTML = `
      <div class="mc-art"><div id="mcFig"></div></div>
      <div class="mc-body">
        <div style="display:flex;justify-content:space-between;align-items:start"><h2>${E.esc(p.title)}</h2><button class="icon-btn" id="mcClose">${icon('x')}</button></div>
        <p>${E.esc(g.what)}</p>
        <div class="facts"><div class="fact"><b id="mcPrepMin"></b><span>подготовка</span></div><div class="fact"><b>${E.fmtDur(recordS(p, g))}</b><span>${p.staged ? 'запись, всего' : 'запись'}</span></div><div class="fact"><b id="mcNe"></b><span>электродов</span></div><div class="fact"><b>${g.signal_title}</b><span>сигнал</span></div><div class="fact"><b>${p.staged ? g.timing.stages.length : p.n_trials}</b><span>${p.staged ? 'записи' : p.n_trials === 1 ? 'этап' : 'этапов'}</span></div></div>
        <div id="mcPath"></div><div class="mut" id="mcNext"></div>
        ${g.montages.length > 1 ? `<div class="seg wz-seg" id="mcM">${g.montages.map((m, i) => `<button data-m="${i}">${E.esc(m.title)}</button>`).join('')}</div>` : ''}
        <div class="cls">${p.paradigm === 'imagery' ? chips(p) : p.classes.map((c) => `<span>${E.esc(c.label)}</span>`).join('')}${p.include_none && p.paradigm !== 'imagery' ? '<span>нет команды</span>' : ''}</div>
        ${p.paradigm === 'imagery' ? `<div class="mut">${IM_FLOW(p)}${kindTag(p.task_kind) ? ' · <b style="color:var(--fair)">' + kindTag(p.task_kind) + '</b>' : ''}</div>
          ${p.task_kind === 'imagery' || p.task_kind === 'mixed' ? '' : `<div class="mut">Записи этого типа не обучают распознавание образов: их используют для контроля или отдельного анализа.</div>`}` : ''}
        ${p.note ? `<div class="mut">${E.esc(p.note)}</div>` : ''}
        ${p.blocked ? `<div class="warnbox">${icon('lock')} ${E.esc(p.blocked_reason)}</div>` : ''}
        ${SCI(g)}
        ${p.blocked || p.staged || p.continuous ? '' : `<details class="adv"><summary>Параметры</summary>
          <div class="row"><span>Испытаний на задачу</span><input class="num" id="oTr" type="number" min="1" max="${p.task ? 400 : 100}" value="${p.trials_per_class}"></div>
          ${p.task ? (p.task.practice ? '<label class="row"><span>Тренировка перед началом</span><input type="checkbox" id="oPrac" checked></label>' : '') + '</details>' : `
          <div class="row"><span>${p.paradigm === 'imagery' ? 'Представление, с' : 'Подсказка, с'}</span><input class="num" id="oCue" type="number" min="0.2" step="0.5" value="${p.cue_s}"></div>
          <div class="row"><span>Отдых, с</span><input class="num" id="oRest" type="number" min="0.5" step="0.5" value="${p.rest_s}"></div></details>`}`}
        <div class="mc-actions"><button class="btn" id="mcPrep" ${p.blocked ? 'disabled' : ''}>${icon('play')}<span>Подготовить</span></button>
          ${sim && !p.blocked && !p.staged ? `<button class="btn ghost" id="mcStart" title="Синтетический сигнал, без электродов"><span>Пробный запуск без платы</span></button>` : ''}</div>
      </div>`;
    const fig = () => { const m = g.montages[mi]; $('#mcFig').innerHTML = m ? E.fig.body(m) : headSvg(p.positions); $('#mcNe').textContent = m ? ne(m) : '—'; $('#mcPrepMin').textContent = m ? `≈ ${m.prep_min} мин` : '—'; $$('#mcM [data-m]').forEach((b) => b.classList.toggle('on', +b.dataset.m === mi)); $('#mcPath').innerHTML = E.pathList(g.timing.path, m && m.prep_min); $('#mcNext').textContent = ''; if (p.staged && m) E.guard(next)(m.id); };
    const next = async (mid) => { const s = await E.api(`/api/mi/state?protocol=${p.id}&montage=${mid}`); if (cur !== p || !$('#mcNext') || g.montages[mi].id !== mid || !s.history.length) return;
      $('#mcPath').innerHTML = E.pathList([g.timing.path[0], ...s.path], g.montages[mi].prep_min); $('#mcNext').textContent = `Следующий этап: ${s.title.toLowerCase()}. ${s.why || ''}`; };
    $$('#mcM [data-m]').forEach((b) => (b.onclick = () => { mi = +b.dataset.m; fig(); })); fig();
    $('#expModal').classList.remove('hidden');
    $('#mcClose').onclick = () => $('#expModal').classList.add('hidden');
    $('#expModal').onclick = (e) => { if (e.target.id === 'expModal') $('#expModal').classList.add('hidden'); };
    if (p.blocked) return;
    const ov = () => (p.staged || p.continuous ? {} : p.task ? { trials_per_class: +$('#oTr').value, ...($('#oPrac') && !$('#oPrac').checked ? { practice: 0 } : {}) } : { trials_per_class: +$('#oTr').value, cue_s: +$('#oCue').value, rest_s: +$('#oRest').value });
    $('#mcPrep').onclick = () => E.openWizard(p, { overrides: ov(), montage: g.montages[mi] && g.montages[mi].id });
    if ($('#mcStart')) $('#mcStart').onclick = E.guard(async () => {
      const o = ov();
      await E.cue.prepare(p); const flagged = cueable(p) && E.cue.on; if (flagged) o.voice_cues = true;
      if (p.paradigm === 'imagery') await ensurePositions(p.positions);
      await E.api('/api/experiments/start', { id: p.id, overrides: o, record: true });
      $('#expModal').classList.add('hidden'); openRun(p, flagged);
    });
  }

  // подсказки звуком/голосом нужны, когда глаза закрыты; там, где звук сам стимул, они отключены (иначе загрязнят данные)
  // подсказка допустима только там, где звук не стимул; запись помечается voice_cues, и обучение пропускает начало сегментов
  const cueable = (p) => p.paradigm !== 'audio' && p.stimulus !== 'audio' && !(p.classes || []).some((c) => EEG.isAudioSpec(c.glyph));
  E.cueable = cueable;
  E.findProtocol = async (id) => { if (!data) await load(); return id ? data.protocols.find((x) => x.id === id) : data.protocols; };
  // ---------- полноэкранный режим ----------
  let savedId = null;
  E.on('recording_saved', (m) => { savedId = m.session && m.session.id; });
  function openRun(p, flagged = false, again = null) {
    savedId = null; $('#expModalCard').classList.remove('wiz');
    const r = $('#runOverlay'); r.classList.remove('hidden');
    r.innerHTML = `<div class="run-main"><div class="run-trial" id="rTrial"></div><div class="run-timer" id="rTimer">0:00</div>
      <div><div class="run-glyph hidden" id="rGlyph"></div><svg class="ic run-ico rest" id="rIco"><use href="#i-dot"/></svg><div class="run-cue rest" id="rCue">Приготовьтесь</div><div class="run-sub" id="rSub"></div><div class="warnbox hidden" id="rWarn" style="margin:1.6rem auto 0;max-width:44rem"></div><div class="run-feed hidden" id="rFeed"></div></div></div>
      <div class="run-bot"><div class="run-bar"><i id="rBar" style="width:0"></i></div><div class="run-strip"><canvas id="rStrip"></canvas></div>
      <div class="run-ctl"><button class="btn ghost" id="rPause">${icon('pause')}<span>Пауза</span></button><button class="btn ghost" id="rStop">${icon('stop')}<span>Завершить</span></button></div></div>`;
    $('#rPause').onclick = E.guard(async () => { const s = await E.api('/api/experiments/pause', { paused: !(E.runSnap && E.runSnap.paused) }); E.runSnap = s; $('#rPause span').textContent = s.paused ? 'Продолжить' : 'Пауза'; });
    $('#rStop').onclick = E.guard(async () => { await E.api('/api/experiments/stop', {}); });
    E.run = { p, again, stage: again && again.stage, active: true, vc: flagged, cues: flagged && E.cue.on };   // звук только если запись помечена voice_cues
    const sb = document.createElement('button'); sb.className = 'btn ghost'; sb.id = 'rSound';
    const paint = () => { sb.innerHTML = `${icon(E.cue.on ? 'volume' : 'volume-off')}<span>${E.cue.on ? 'Подсказки звуком' : 'Звук выключен'}</span>`; };
    paint(); sb.onclick = () => { E.cue.set(!E.cue.on); E.run.cues = E.run.vc && E.cue.on; paint(); E.paintVoice(); }; if (flagged) $('.run-ctl').prepend(sb);
    takeEarly();
  }
  E.openRun = openRun;
  E.openProtocol = E.guard(async (id, montage) => { if (!data) await load(); E.show("experiments"); await openCard(id, montage); });
  function closeRun() { E.cue.stop(); E.task.end(); const lamp = $('#rLamp'); if (lamp) { lamp.remove(); $('.run-main').classList.remove('has-lamp'); } if (E.run && E.run.stage === 'control') E.api('/api/mi/stop', {}).catch(() => {}); $('#runOverlay').classList.add('hidden'); E.run = null; }
  E.on('exp_autopause', (m) => {
    if (!E.run) return E.toast(m.reason + (m.action ? '. ' + m.action : ''), true);
    if (m.kind === 'contact') return;  // пропавший контакт: quality.js
    $('#rWarn').textContent = m.reason + '. Студия сама подключается заново: держите плату рядом и проверьте, что она включена.';
    $('#rWarn').classList.remove('hidden'); E.run.lost = true;
    if (E.run.cues) E.cue.say('lost');
  });
  const back = () => {
    if (!E.run || !E.run.lost) return; E.run.lost = false;
    $('#rWarn').textContent = 'Связь восстановлена. Устройтесь удобно и нажмите «Продолжить». Прерванный участок в расчёт не войдёт.';
    if (E.run.cues) E.cue.say('restored');
  };
  E.on('link', (m) => { if (m.state === 'restored') back(); });
  E.on('stream', (m) => { if (m.live) back(); });
  E.on('exp_state', (m) => {
    if (!E.run) return; E.runSnap = m;
    if (!!m.paused !== !!E.run.paused) {
      E.run.paused = !!m.paused;
      if (E.run.cues && m.paused && !E.run.lost && !E.run.contact) E.cue.say('paused');
      if (E.run.cues && !m.paused) {
        E.cue.stop(); if (m.phase === 'prep') E.cue.begin(m.remaining);
        else if (E.run.p.continuous && m.phase === 'cue' && m.remaining > 3) { const c = E.run.p.classes.find((x) => x.id === m.class_id); if (c) E.cue.fire('cls', { text: c.cue }); }  // остаток этапа в расчёт не идёт, но участник должен знать, что делать
      }  // при продолжении внутри этапа голос молчит: он попал бы в измерение
    }
    if ($('#rPause')) $('#rPause span').textContent = m.paused ? 'Продолжить' : 'Пауза';
    if (!m.paused) $('#rWarn').classList.add('hidden');
    if (m.paradigm === 'imagery') { const k = m.phase + ':' + m.trial; if (E.run.k !== k) { E.run.k = k; imagerySegment(m); } }  // и при возврате к идущему эксперименту
    $('#rTimer').textContent = E.fmtTime(m.remaining); $('#rBar').style.width = (m.progress * 100).toFixed(1) + '%';
    $('#rTrial').textContent = (E.run.stage ? E.lamp.STAGE[E.run.stage] + ' · ' : '') + (m.phase === 'prep' ? 'Подготовка' : m.trial >= 0 && m.phase !== 'done' ? `Испытание ${Math.min(m.trial + 1, m.n_trials)} из ${m.n_trials}` : '');
  });
  // Подготовка может начаться раньше, чем страница получит ответ на «Начать»: событие ждёт открытия экрана опыта, иначе инструкция не прозвучала бы
  let early = null;
  const takeEarly = () => {
    const x = early; early = null; if (!x) return;
    const late = (performance.now() - x.at) / 1000; if (late < Math.min(5, x.m.dur || 0)) onExpEvent({ ...x.m, dur: x.m.dur - late });
  };
  E.on('exp_event', (m) => { if (E.run) onExpEvent(m); else early = m.kind === 'segment_start' && m.phase === 'prep' ? { m, at: performance.now() } : null; });
  function onExpEvent(m) {
    const cue = $('#rCue'), ico = $('#rIco'), sub = $('#rSub');
    if (E.task.event(m)) return;
    if (m.kind === 'segment_start' && m.paradigm === 'imagery') return imagerySegment(m);
    if (m.kind === 'segment_start') {
      const rest = m.phase !== 'cue' || E.run.p.stimulus === 'audio';  // звук — стимул: экран не меняется, иначе он сам подсказал бы класс и вызвал бы ответ
      const cls = E.run.p.classes.find((c) => c.id === m.class_id);
      cue.textContent = m.phase === 'prep' ? 'Приготовьтесь' : rest ? '+' : (cls ? cls.cue : m.label);
      cue.className = 'run-cue' + (rest ? ' rest' : '') + (cue.textContent.length > 20 ? ' long' : ''); ico.setAttribute('class', 'ic run-ico' + (rest ? ' rest' : '')); ico.style.visibility = rest ? 'hidden' : 'visible';
      ico.innerHTML = `<use href="#i-${rest ? 'dot' : (cls && window.ICONS[cls.icon] ? cls.icon : 'dot')}"/>`;
      sub.textContent = rest ? (m.phase === 'prep' ? E.run.p.instruction : E.run.p.stimulus === 'audio' ? '' : 'Отдых') : '';
      if (E.run.cues && E.run.vc && m.stimulus !== 'audio') {
        if (m.phase === 'prep') E.cue.fire('prep', { text: E.run.p.instruction, dur: m.dur, ref: m });
        else if (rest) { if (m.phase === 'rest') E.cue.fire('rest', { dur: m.dur, ref: m }); }
        else E.cue.fire('cls', { text: cls ? cls.cue : m.label, idx: Math.max(0, E.run.p.classes.findIndex((c) => c.id === m.class_id)), ref: m });
      }
      if (m.stimulus === 'audio' && cls && EEG.isAudioSpec(cls.glyph)) logStim(m, EEG.playStim(cls.glyph));
      const gl0 = $('#rGlyph'); gl0.classList.add('hidden'); gl0.innerHTML = '';
      if (!rest && cls && EEG.isSpec(cls.glyph) && !EEG.isAudioSpec(cls.glyph)) { gl0.innerHTML = EEG.glyph(cls.glyph); gl0.classList.remove('hidden'); }
    }
    if (m.kind === 'finished' || m.kind === 'aborted') {
      if (E.run.cues) { if (m.kind === 'finished') E.cue.fire('end'); else E.cue.say('stopped'); }
      cue.textContent = m.kind === 'finished' ? 'Готово' : 'Остановлено'; cue.className = 'run-cue'; ico.style.visibility = 'hidden'; sub.textContent = 'Запись сохранена';
      $('#rGlyph').classList.add('hidden');
      $('#rPause').classList.add('hidden');
      $('#rStop').innerHTML = `${icon('check')}<span>Закрыть</span>`; $('#rStop').onclick = () => { closeRun(); if (savedId) E.toast('Запись сохранена: «Результаты», вкладка «Отчёты»'); };
      const add = (cls, ic, t, fn) => { const b = document.createElement('button'); b.className = 'btn ' + cls; b.innerHTML = `${icon(ic)}<span>${t}</span>`; b.onclick = fn; $('.run-ctl').appendChild(b); };
      const p = E.run.p, ag = E.run.again;
      if (E.run.stage) return E.lamp.finish(m, add, closeRun, () => savedId);
      if (E.openWizard && p.title) add('ghost', 'replay', 'Повторить', () => { closeRun(); E.openWizard(p, { repeat: true, ...(ag || {}) }); });
      if (p.trainable) add('ghost', 'chip', 'К обучению', () => { closeRun(); E.show('training'); });
      add('', 'check', 'Показать отчёт', () => { const id = savedId; closeRun(); if (id) E.openResult(id); else E.show('results'); });
    }
  }
  // «Мысленные образы»: подсказка (образ) -> пауза (крестик) -> представление (тот же крестик, ярче) -> отдых
  // начало звука фиксируется подтверждением показа (render_ack, timesync.js); здесь только запоминаем длительность для паузы
  function logStim(m, ms) { E.lastStim = { at: Date.now(), ms, event: m.event_id || null }; }
  function imagerySegment(m) {
    const cue = $('#rCue'), ico = $('#rIco'), sub = $('#rSub'), gl = $('#rGlyph'), feed = $('#rFeed');
    ico.style.visibility = 'hidden';
    gl.classList.add('hidden'); gl.innerHTML = '';
    if (m.phase !== 'rest') feed.classList.add('hidden');
    const cls = (E.run.p.classes || []).find((c) => c.id === (m.shown || m.class_id));
    if (m.phase === 'show' && cls) {
      if (EEG.isAudioSpec(cls.glyph)) logStim(m, EEG.playStim(cls.glyph));
      gl.innerHTML = EEG.glyph(EEG.glyphOf(cls)); gl.classList.remove('hidden');
      cue.textContent = cls.label; cue.className = 'run-cue small'; sub.textContent = '';
    } else if (m.phase === 'imagine' && m.shown && cls) {  // реальный просмотр: образ остаётся на экране
      gl.innerHTML = EEG.glyph(EEG.glyphOf(cls)); gl.classList.remove('hidden');
      cue.textContent = ''; cue.className = 'run-cue small'; sub.textContent = '';
    } else if (m.phase === 'delay') {
      cue.textContent = '+'; cue.className = 'run-cue cross'; sub.textContent = '';
    } else if (m.phase === 'imagine') {
      cue.textContent = '+'; cue.className = 'run-cue cross go'; sub.textContent = '';
      if (E.run.cues) E.cue.fire('go');  // нейтральный сигнал: одинаков для всех образов, класс не раскрывает
    } else if (m.phase === 'prep') {
      cue.textContent = 'Приготовьтесь'; cue.className = 'run-cue rest'; sub.textContent = E.run.p.instruction || '';
      if (E.run.cues) E.cue.fire('prep', { text: E.run.p.instruction, dur: m.dur, ref: m.event_id ? m : null });
    } else {
      cue.textContent = 'Отдых'; cue.className = 'run-cue rest'; sub.textContent = '';
      if (E.run.cues && m.phase === 'rest') E.cue.fire('rest', { dur: m.dur, ref: m.event_id ? m : null });
    }
  }
  E.on('imagery_trial', (t) => {  // итог испытания раскрывается только после интервала представления
    if (!E.run || !E.run.p) return;
    const feed = $('#rFeed'), nm = (id) => { const c = (E.run.p.classes || []).find((x) => x.id === id); return c ? c.label : id; };
    feed.innerHTML = `${EEG.glyph(t.target)}<span>Цель: ${E.esc(nm(t.target))} · распознано: ${t.predicted ? E.esc(nm(t.predicted)) : '—'}${t.confident ? '' : ' (неуверенно)'}</span><b class="${t.correct ? 'ok' : 'bad'}">${t.correct ? 'верно' : 'неверно'}</b>`;
    feed.classList.remove('hidden');
  });
  E.on('imagery_check_done', (m) => {
    const s = m.summary; if (!E.run || !s || !s.n_trials) return;
    $('#rSub').textContent = `Верно ${s.correct} из ${s.n_trials}${s.accuracy != null ? ' · ' + (s.accuracy * 100).toFixed(0) + '%' : ''} · шанс ${(s.chance * 100).toFixed(0)}%${s.synthetic ? ' · синтетика' : ''}`;
  });
  // мини-полоса сигнала внизу
  function strip() {
    const cv = $('#rStrip'); if (E.run && cv && E.buf) {
      const { g, w, h, dpr } = CH.fit(cv); g.clearRect(0, 0, w, h);
      const N = Math.round(E.fs * 6), lh = h / E.nch;
      for (let c = 0; c < E.nch; c++) {
        const a = E.buf[c]; g.strokeStyle = E.chColor(c); g.globalAlpha = 0.85; g.lineWidth = dpr; g.beginPath();
        let sd = 0; for (let k = 0; k < N; k += 8) { const v = a[((E.total - 1 - k) % E.bufLen + E.bufLen) % E.bufLen]; sd += v * v; } sd = Math.sqrt(sd / (N / 8)) || 1;
        const sc = (lh * 0.42) / (3.5 * sd);
        for (let x = 0; x < w; x += 2) { const s = E.total - N + Math.floor((x / w) * N); if (s < 0) continue; const y = lh * (c + .5) - a[s % E.bufLen] * sc; x ? g.lineTo(x, y) : g.moveTo(x, y); }
        g.stroke();
      }
      g.globalAlpha = 1;
    }
    requestAnimationFrame(strip);
  }
  requestAnimationFrame(strip);
  E.on('view', (v) => { if (v === 'experiments' && !data) E.guard(load)(); });
  E.initExperiments = E.guard(load);
})();
