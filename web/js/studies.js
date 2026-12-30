// Экран «Исследования»: единый каталог направлений, рабочий цикл (собрать -> обучить -> проверить -> применить),
// исследовательская спецификация протокола, совместимость записей и моделей, демонстрация визуализаторов (явно помечена).
(function () {
  const E = EEG;
  const Q = new URLSearchParams(location.search);
  let cat = null, sel = Q.get('study') || null, list = null, demoTimer = null;

  const STATUS = { runnable: '', blocked: 'заблокирован', planned: 'план' };
  const IV_ROLE = { windowed: 'win', excluded: 'ex', rest_class: '' };
  const SRC = { stimulus_displayed: 'показанный стимул', physical_action: 'физическое действие', instructed_mental: 'заданное мысленное действие', user_confirmation: 'подтверждение пользователя', system: 'система' };

  async function load() {
    if (!list) $('#stList').innerHTML = '<div class="empty">Загружаю…</div>';
    list = await E.api('/api/studies');
    const dirs = list.directions.filter((d) => list.studies.some((s) => s.direction === d.id) || d.id === 'custom');
    if (!cat) cat = (sel && (list.studies.find((s) => s.id === sel) || {}).direction) || dirs[0].id;
    $('#stTabs').innerHTML = dirs.map((d) => `<button class="tab ${d.id === cat ? 'on' : ''}" data-d="${d.id}">${E.esc(d.title)}</button>`).join('');
    $$('#stTabs .tab').forEach((b) => (b.onclick = () => { cat = b.dataset.d; sel = cat === 'custom' ? null : ((list.studies.find((s) => s.direction === cat) || {}).id || null); renderList(); if (sel) E.guard(detail)(sel); else { $('#stDetail').innerHTML = ''; if (cat === 'custom') renderCustom(); } $$('#stTabs .tab').forEach((x) => x.classList.toggle('on', x === b)); }));
    if (!sel && cat !== 'custom') sel = (list.studies.find((s) => s.direction === cat) || {}).id || null;  // сразу показываем первое исследование
    renderList();
    if (sel) E.guard(detail)(sel);
  }

  function renderList() {
    const items = list.studies.filter((s) => s.direction === cat);
    $('#stList').innerHTML = items.map((s) => `<button class="st-item ${s.id === sel ? 'on' : ''}" data-id="${s.id}">
      <div class="t"><span>${E.esc(s.title)}</span>${s.status !== 'runnable' ? `<span class="tag warn">${s.status === 'planned' ? 'план ' + E.esc(s.stage) : STATUS[s.status]}</span>` : (s.n_sessions ? `<span class="tag ok">${s.n_sessions} зап.${s.n_models ? ' · модель' : ''}</span>` : '<span class="tag dim">нет данных</span>')}</div>
      <div class="s">${E.esc(s.method_title)} · ${E.esc(SRC[s.label_source] || s.label_source)}</div></button>`).join('')
      || '<div class="mut" style="padding:.8rem">Пользовательские исследования создаются справа.</div>';
    $$('#stList .st-item').forEach((b) => (b.onclick = () => { sel = b.dataset.id; renderList(); E.guard(detail)(sel); }));
    if (cat === 'custom' && !sel) renderCustom();
  }

  const step = (k, n, w, extra) => `<div class="st-step ${w.available ? '' : 'off'}"><span class="n">${n}</span><span class="t">${E.esc(list.workflow_titles[k])}</span>
    <span class="why">${w.available ? (w.demo_note ? '' : '') : E.esc(w.reason || (w.reasons || []).join('; '))}</span>${extra || ''}</div>`;

  async function detail(id) {
    stopDemo();
    const d = await E.api('/api/studies/' + id);
    const sp = d.spec, wf = d.workflow;
    const ivs = `<div class="tl">${sp.intervals.map((i) => `<div class="tl-s ${i.role === 'windowed' ? 'win' : i.role === 'excluded' ? '' : 'rest'}" title="${E.esc(i.note)}" style="flex:1"><i></i><span>${E.esc(E.PHN[i.phase] || i.phase)}</span><b>${i.role === 'windowed' ? 'в обучение' : i.role === 'excluded' ? 'не используется' : 'класс «покой»'}</b></div>`).join('')}</div>`;
    const sess = d.sessions.slice(0, 20).map((s) => `<label class="check ${s.compatible ? '' : 'dis'}"><input type="checkbox" data-sid="${s.id}" ${s.compatible ? 'checked' : 'disabled'}><span class="${s.compatible ? 'ok' : 'bad'}" style="flex:1">${E.esc(s.title || s.id)} — ${s.compatible ? E.esc(s.notes.join('; ') || 'без замечаний') : E.esc(s.problems.join('; '))}</span><span class="tag ${s.source_kind === 'simulator' ? 'sim' : ''}">${E.kindLabel(s.source_kind)}</span></label>`).join('');
    const mods = d.models.slice(0, 12).map((m, i) => `<label class="check ${m.compatible ? '' : 'dis'}"><input type="radio" name="stModel" value="${m.id}" ${m.compatible ? '' : 'disabled'} ${m.compatible && !d.models.slice(0, i).some((x) => x.compatible) ? 'checked' : ''}><span class="${m.compatible ? 'ok' : 'bad'}" style="flex:1">${E.esc(m.algorithm || m.id)} — ${m.compatible ? 'совместима с исследованием, потоком и монтажом' : E.esc(m.problems.join('; '))}</span><span class="tag ${m.source_kind === 'simulator' ? 'sim' : ''}">${E.esc(m.label || '')}</span></label>`).join('');
    $('#stDetail').innerHTML = `
      <div class="st-head"><h2>${E.esc(d.title)}</h2><p>${E.esc(d.summary)}</p></div>
      ${d.status === 'blocked' ? `<div class="warnbox">${icon('lock')} ${E.esc(d.blocked_reason)}</div>` : ''}
      ${d.status === 'planned' ? `<div class="warnbox">Запланировано на этап ${E.esc(d.stage)}: сбор и обучение пока недоступны. Метод разметки зафиксирован заранее, чтобы данные не смешивались.</div>` : ''}
      <div class="st-flow">
        ${step('collect', '1', wf.collect, wf.collect.available && d.protocol ? `<button class="btn sm" id="stCollect">${icon('play')}<span>Открыть эксперимент</span></button>` : wf.collect.available ? `<button class="btn sm" data-go="${String(d.id).startsWith('txt_') ? 'typing' : 'lab'}">${icon('play')}<span>${String(d.id).startsWith('txt_') ? 'Открыть «Печать»' : 'Открыть «Лабораторию»'}</span></button>` : '')}
        ${step('train', '2', wf.train, wf.train.available ? `<button class="btn sm ghost" id="stTrain">${icon('chip')}<span>Обучение</span></button>` : '')}
        ${step('check', '3', wf.check, `<button class="btn sm ghost" id="stDemo">${icon('eye')}<span>Показать демо</span></button>`)}
        ${step('apply', '4', wf.apply, '')}
      </div>
      <div class="panel"><div class="panel-t"><span>Протокол исследования</span><span class="mut">${E.esc(d.method_title)}</span></div>
        <dl class="st-spec">
          <dt>Задача человека</dt><dd>${E.esc(sp.task_human)}</dd>
          <dt>Источник разметки</dt><dd>${E.esc(SRC[sp.label_source] || sp.label_source)}</dd>
          <dt>Что размечается</dt><dd>${E.esc(sp.label_what)}</dd>
          <dt>Ход задания</dt><dd>${ivs}</dd>
          <dt>Контроли</dt><dd>${sp.controls.map((c) => E.esc(c)).join('<br>')}</dd>
          <dt>Монтаж</dt><dd>${sp.montage.map((m) => `<span class="gchip">${E.esc(m)}</span>`).join(' ')}${d.montage_matches ? '' : '<br><span class="mut">Текущие электроды отличаются; их можно поставить на экране «Сигнал».</span>'}</dd>
          <dt>Формат результата</dt><dd>${E.esc(sp.result_format)}</dd>
        </dl></div>
      <div class="panel"><div class="panel-t"><span>Результат: ${E.esc(list.visualizers[sp.visualization])}</span><span class="mut" id="stDemoTag"></span></div>
        <div class="st-viz"><div id="stViz"><div class="mut">Демонстрация показывает, как выглядит результат. Она не использует EEG.</div></div><div class="mut">Отказ показывается, когда уверенность ниже порога: действие не выбирается.</div></div></div>
      <div class="panel"><div class="panel-t"><span>Записи и модели исследования</span><span class="mut"></span></div>
        <div class="st-compat" id="stWork">
          <b>Записи</b>${sess || '<span class="mut">Нет записей этого исследования</span>'}
          ${wf.train.available || d.sessions.some((x) => x.compatible) ? `<div class="mut">Для обучения выбираются только совместимые записи.</div>
            <div><button class="btn sm" id="stTrainGo" ${wf.train.available ? '' : 'disabled'}>${icon('chip')}<span>Обучить на выбранных</span></button> <span class="mut" id="stTrainMsg"></span></div>` : ''}
          <b>Модели</b>${mods || '<span class="mut">Нет моделей этого исследования</span>'}
          ${d.models.some((m) => m.compatible) ? `<div><button class="btn sm" id="stCheckGo">${icon('check')}<span>Проверить выбранную модель</span></button>
            ${wf.check.realtime_available ? `<button class="btn sm ghost" id="stRtGo">${icon('eye')}<span>Слепая проверка в реальном времени</span></button>` : ''}</div>` : ''}
          <div id="stCheckRes"></div>
          <details class="adv"><summary>Технические подробности</summary><dl class="st-spec"><dt>Допустимые модели</dt><dd>${sp.models.length ? sp.models.join(', ') : 'обучение не предусмотрено'}</dd><dt>Группа совместимости</dt><dd>${E.esc(d.compat_group)}</dd><dt>Хэш спецификации</dt><dd>${E.esc(d.spec_digest)} · версия ${d.spec.version}</dd></dl></details></div></div>`;
    wireWork(d);
    const c = $('#stCollect'); if (c) c.onclick = () => (d.custom ? E.guard(() => runStudy(d))() : E.openProtocol(d.protocol.id));
    const t = $('#stTrain'); if (t) t.onclick = () => E.show('training');
    $('#stDemo').onclick = () => startDemo(d);
  }

  const pickedSessions = () => $$('#stWork input[data-sid]:checked').map((i) => i.dataset.sid);
  const pickedModel = () => ($('#stWork input[name=stModel]:checked') || {}).value;
  const onBoard = () => { const s = E.state && E.state.source; return !!s && (s.kind === 'npg' || s.device_id && s.kind !== 'dataset') && !s.simulated; };
  async function runStudy(d, extra) {
    if (!onBoard()) { await E.api('/api/positions', { positions: d.spec.montage }); await E.refresh(); }  // на плате каналы названы подтверждённой схемой
    await E.cue.prepare(d.protocol);
    const voice = E.cue.on && ['control', 'calibration', 'cognitive', 'custom'].includes(d.direction);  // звук — не стимул в этих исследованиях
    await E.api(`/api/studies/${d.id}/run`, { record: true, expect_digest: d.spec_digest, ...(voice ? { overrides: { voice_cues: true } } : {}), ...(extra || {}) });
    await E.refresh(); E.show('experiments'); E.openRun(d.protocol, voice);
  }
  function wireWork(d) {
    const tg = $('#stTrainGo');
    if (tg) tg.onclick = E.guard(async () => {
      const ids = pickedSessions(); if (ids.length < 2) { E.toast('Выберите минимум две совместимые записи', true); return; }
      await E.api(`/api/studies/${d.id}/train`, { sessions: ids });
      $('#stTrainMsg').textContent = 'Обучение…';
      const poll = async () => {
        const st = await E.api('/api/train/state');
        if (st.running) { $('#stTrainMsg').textContent = `${st.message || 'Обучение'} · ${(st.progress * 100).toFixed(0)}%`; return setTimeout(E.guard(poll), 1200); }
        if (st.error) { $('#stTrainMsg').textContent = st.error; return; }
        E.toast('Модель обучена'); load();
      };
      E.guard(poll)();
    });
    const cg = $('#stCheckGo');
    if (cg) cg.onclick = E.guard(async () => {
      const mid = pickedModel(); if (!mid) return;
      const r = await E.api(`/api/studies/${d.id}/check`, { model_id: mid });
      const t = r.independent_test || {};
      const per = (t.per_class || []).map((c) => [c.class, c.recall || 0]);
      $('#stCheckRes').innerHTML = `<div class="viz-wrap">${r.synthetic ? '<div class="viz-demo ann-sim">Синтетика: данные симулятора, не ЭЭГ человека</div>' : ''}
        <div class="pbar"><span>верных ответов, среднее по классам</span><div class="track"><i style="width:${((t.balanced_accuracy || 0) * 100).toFixed(0)}%"></i></div><span>${((t.balanced_accuracy || 0) * 100).toFixed(0)}%</span></div>
        <div class="pbar"><span>уровень случайного</span><div class="track"><i style="width:${((t.chance || 0) * 100).toFixed(0)}%;opacity:.4"></i></div><span>${((t.chance || 0) * 100).toFixed(0)}%</span></div>
        <div class="mut">Вероятность случайного результата (p): ${t.permutation && t.permutation.p_value != null ? CH.num(t.permutation.p_value, 3) : 'нет'} · ${E.esc(r.note)}</div>
        ${per.length ? `<div class="mut">Полнота по классам (независимая оценка, не демо):</div><div class="ctl-bars">${per.map(([c, p]) => `<div class="pbar"><span>${E.esc(c)}</span><div class="track"><i style="width:${(p * 100).toFixed(0)}%"></i></div><span>${(p * 100).toFixed(0)}%</span></div>`).join('')}</div>` : ''}</div>`;
    });
    const rt = $('#stRtGo');
    if (rt) rt.onclick = E.guard(async () => { const mid = pickedModel(); if (!mid) return; await runStudy(d, { realtime_check: true, model_id: mid }); });
  }

  function stopDemo() { if (demoTimer) { clearInterval(demoTimer); demoTimer = null; } }
  function startDemo(d) {
    stopDemo();
    const p = d.protocol, cls = p ? p.classes.map((c) => c.id) : ['a', 'b', 'c'];
    const labels = Object.fromEntries((p ? p.classes : cls.map((c) => ({ id: c, label: c }))).map((c) => [c.id, c.label || c.id]));
    if (p && p.include_none) { cls.push('none'); labels.none = 'нет команды'; }
    const kind = d.spec.visualization;
    const t0 = Date.now();
    const draw = () => {
      if (document.hidden || !$('#stViz')) return;
      const t = (Date.now() - t0) / 1000;  // часы читают системное время, а не считают тики
      $('#stViz').innerHTML = E.viz.render(kind, E.viz.demoState(kind, cls, labels, t, d.id, 0.5));
      $('#stDemoTag').textContent = 'ДЕМО · синтетика';
    };
    draw(); demoTimer = setInterval(draw, 1200);
  }

  // ---- пользовательское исследование: типизированная форма; источник разметки выводится из метода сервером ----
  let checked = null;
  function renderCustom() {
    const ms = list.custom_methods;
    $('#stDetail').innerHTML = `<div class="st-head"><h2>Своё исследование</h2><p>Задайте классы, метод и монтаж. Источник разметки определяется методом и не выбирается вручную; сервер проверяет описание.</p></div>
      <div class="panel"><div class="panel-t"><span>Описание</span></div><div class="st-form">
        <div class="row"><span>Название</span><input type="text" id="cuT" value="${E.tr('Моё исследование')}" maxlength="80"></div>
        <div class="row"><span>Метод разметки</span><select id="cuM">${ms.map((m) => `<option value="${m.id}">${E.esc(m.title)}</option>`).join('')}</select></div>
        <div class="row"><span>Классы (через запятую, 2–8)</span><input type="text" id="cuC" value="${E.tr('Лёгкая, Сложная')}"></div>
        <div class="row"><span>Электроды (через запятую)</span><input type="text" id="cuP" value="F3, Fz, F4, C3, Cz, C4"></div>
        <details class="adv"><summary>Параметры</summary>
          <div class="row"><span>Задача, с</span><input class="num" id="cuCue" type="number" min="1" max="60" value="4"></div>
          <div class="row"><span>Отдых, с</span><input class="num" id="cuRest" type="number" min="1" max="30" value="3.5"></div>
          <div class="row"><span>Повторений на класс</span><input class="num" id="cuTr" type="number" min="5" max="60" value="20"></div></details>
        <div class="mut" id="cuInfo"></div>
        <div class="mc-actions"><button class="btn ghost" id="cuCheck"><span>Проверить</span></button><button class="btn" id="cuStart" disabled>${icon('play')}<span>Начать</span></button></div>
      </div></div>`;
    const build = () => {
      const labs = $('#cuC').value.split(',').map((x) => x.trim()).filter(Boolean);
      return { kind: 'study', title: $('#cuT').value, direction: 'custom', method: $('#cuM').value,
        classes: labs.map((l, i) => ({ id: 'k' + (i + 1), label: l })), cue_s: +$('#cuCue').value, rest_s: +$('#cuRest').value,
        trials_per_class: +$('#cuTr').value, montage: $('#cuP').value.split(',').map((x) => x.trim()).filter(Boolean) };
    };
    $('#cuCheck').onclick = async () => {
      try {
        const r = await E.api('/api/studies/custom/validate', build());
        checked = { digest: r.spec_digest, def: build(), protocol: r.protocol };
        $('#cuInfo').textContent = `Допустимо. Идентификатор: ${r.study_id}. Источник разметки: ${SRC[r.label_source]}. Хэш: ${r.spec_digest}`; $('#cuStart').disabled = false;
      } catch (e) { $('#cuInfo').textContent = e.message; $('#cuStart').disabled = true; }
    };
    $('#cuStart').onclick = E.guard(async () => {
      const custom = checked && JSON.stringify(checked.def) === JSON.stringify(build()) ? checked.def : null;
      if (!custom) { E.toast('Описание изменилось: повторите проверку', true); $('#cuStart').disabled = true; return; }
      if (!onBoard()) { await E.api('/api/positions', { positions: custom.montage }); await E.refresh(); }
      await E.cue.prepare(checked.protocol);
      await E.api('/api/experiments/start', { id: 'custom_study', custom, record: true, expect_digest: checked.digest, ...(E.cue.on ? { overrides: { voice_cues: true } } : {}) });
      await E.refresh(); E.show('experiments'); E.openRun(checked.protocol, E.cue.on);
    });
    $$('#view-studies .st-form input, #view-studies .st-form select').forEach((i) => (i.oninput = i.onchange = () => { $('#cuStart').disabled = true; }));
  }

  E.on('profile', () => { if (E.view === 'studies') E.guard(load)(); });  // данные другого профиля не должны оставаться на экране
  E.on('view', (v) => { if (v !== 'studies') stopDemo(); if (v === 'studies') E.guard(load)(); });
  document.addEventListener('visibilitychange', () => { if (document.hidden) stopDemo(); });
})();
