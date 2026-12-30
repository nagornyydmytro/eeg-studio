// Экран «Обучение»: одна кнопка, сравнение кандидатов, честная независимая оценка.
(function () {
  const E = EEG;
  let sessions = [], picked = new Set(), result = null, lastModels = [], lastActive = null;

  const EMPTY = () => E.empty('chip', 'Здесь появится оценка модели', 'Модель всегда проверяется на отдельной записи, которой не было при обучении.', ['Отметьте записи слева', 'Нажмите «Обучить»', 'Проверьте результат и выберите модель']);
  async function load() {
    const own = new Set((await E.findProtocol()).filter((p) => p.own_model).map((p) => p.id));  // у этих опытов свой порядок обучения
    sessions = (await E.api('/api/sessions')).sessions.filter((s) => s.status === 'done' && s.experiment && s.experiment.id && !own.has(s.experiment.id));
    renderList();
    await renderModels();
    if (!result && !lastModels.length) $('#trainRes').innerHTML = EMPTY();
    if (!result && lastModels.length) {  // сразу показываем итоги активной (или последней) модели
      const m = lastModels.find((x) => x.id === lastActive) || lastModels[0];
      result = await E.api('/api/models/' + m.id); showResult();
    }
  }
  function renderList() {
    const kinds = new Set([...picked].map((id) => sessions.find((s) => s.id === id)?.source_kind));
    const kind = [...kinds][0];
    const first = sessions.find((s) => picked.has(s.id) && s.experiment && s.experiment.category === 'imagery');  // образы: один протокол и один вид задачи
    const kt = (s) => ({ control: ' · контроль', perception: ' · просмотр' }[s.experiment && s.experiment.task_kind] || '');
    $('#trainList').innerHTML = sessions.length ? sessions.map((s) => {
      const imOther = first && s.experiment.category === 'imagery' && (s.experiment.id !== first.experiment.id || s.experiment.task_kind !== first.experiment.task_kind || JSON.stringify(s.experiment.classes || []) !== JSON.stringify(first.experiment.classes || []));
      const dis = (kind && s.source_kind !== kind) || imOther || (first && s.experiment.category !== 'imagery');
      return `<label class="check ${dis ? 'dis' : ''}"><input type="checkbox" data-id="${s.id}" ${picked.has(s.id) ? 'checked' : ''}><span style="flex:1">${E.esc(s.title)}${kt(s)}<br><span class="mut">${new Date(s.started * 1000).toLocaleString('ru-RU', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' })} · ${E.fmtDur((s.n_samples || 0) / s.fs)}</span></span><span class="tag ${s.source_kind === 'simulator' ? 'sim' : ''}">${E.kindLabel(s.source_kind)}</span></label>`;
    }).join('') : '' + E.empty('clock', 'Записей пока нет', 'Проведите эксперимент с записью — он появится здесь.', null, ['Перейти к экспериментам', 'experiments']) + '';
    $$('#trainList input').forEach((i) => (i.onchange = () => { i.checked ? picked.add(i.dataset.id) : picked.delete(i.dataset.id); renderList(); }));
    $('#trainHint').textContent = kind ? `источник: ${E.kindLabel(kind)} (разные источники не смешиваются)` : 'можно выбрать несколько';
    $('#trainBtn').disabled = picked.size === 0 || (E.state && E.state.train_running);
  }
  async function renderModels() {
    const r = await E.api('/api/models');
    lastModels = r.models; lastActive = r.active;
    if (!E.protocols) E.protocols = await E.api('/api/experiments');
    const lbl = {}; E.protocols.protocols.forEach((p) => p.classes.forEach((c) => (lbl[c.id] = c.label.toLowerCase())));
    $('#modelList').innerHTML = r.models.length ? r.models.map((m) => `<div class="check" style="cursor:default"><span style="flex:1">${E.esc(m.algorithm_name)}<br><span class="mut">${CH.num(m.balanced_accuracy * 100, 0)}% · ${m.classes.filter((c) => c !== 'none').map((c) => E.esc(lbl[c] || c)).join(', ')}</span></span><span class="tag ${m.label === 'СИНТЕТИКА' ? 'sim' : ''}">${m.label === 'СИНТЕТИКА' ? 'синтетика' : E.esc(m.label)}</span><button class="btn ghost" data-v="${m.id}" style="padding:.25rem .6rem">Итоги</button><button class="btn ghost" data-u="${m.id}" style="padding:.25rem .6rem">${r.active === m.id ? 'Активна' : 'Выбрать'}</button></div>`).join('') : '<div class="mut" style="padding:.6rem">Моделей пока нет</div>';
    $$('[data-v]', $('#modelList')).forEach((b) => (b.onclick = E.guard(async () => { result = await E.api('/api/models/' + b.dataset.v); showResult(); })));
    $$('[data-u]', $('#modelList')).forEach((b) => (b.onclick = E.guard(async () => { await E.api('/api/model/load', { id: b.dataset.u }); E.toast('Модель выбрана для распознавания'); await E.refresh(); renderModels(); })));
  }
  $('#trainBtn').onclick = E.guard(async () => {
    await E.api('/api/train', { sessions: [...picked] });
    $('#trainProg').classList.remove('hidden'); $('#trainBtn').disabled = true; poll();
  });
  async function poll() {
    const s = await E.api('/api/train/state');
    $('#trainProg i').style.width = (s.progress * 100) + '%'; $('#trainMsg').textContent = s.message;
    if (s.running) return setTimeout(poll, 500);
    $('#trainBtn').disabled = picked.size === 0;
    if (s.error) { E.toast(s.error, true); return; }
    result = await E.api('/api/train/result'); showResult(); renderModels();
  }
  const pct = (v) => (v == null || v !== v ? '—' : CH.num(v * 100, 0) + '%');
  async function showResult() {
    const r = result, t = r.test, d = r.data;
    if (!E.protocols) E.protocols = await E.api('/api/experiments');
    const names = { none: 'нет команды' };
    (E.protocols.shapes || []).forEach((x) => (names[x.id] = x.label.toLowerCase()));
    E.protocols.protocols.forEach((p) => p.classes.forEach((c) => { if (!names[c.id]) names[c.id] = c.label.toLowerCase(); }));
    const cn = (c) => names[c] || c;
    const cands = r.candidates.filter((c) => c.ok);
    $('#trainRes').innerHTML = `
      ${r.source_kind === 'simulator' ? '<div class="banner ann-sim">Синтетика: данные симулятора, не ЭЭГ человека</div>' : ''}
      ${r.warnings.filter((w) => !w.startsWith('Данные синтетические')).map((w) => `<div class="banner">${E.esc(w)}</div>`).join('')}
      <div class="kpis">
        <div class="kpi"><b>${pct(t.balanced_accuracy)}</b><span>верных ответов в среднем по командам · угадывание дало бы ${pct(t.chance)}</span></div>
        <div class="kpi"><b>${pct(t.macro_f1)}</b><span title="Мера F1: падает и от пропусков, и от ложных срабатываний">точность вместе с полнотой (F1)</span></div>
        <div class="kpi"><b>${CH.num(t.latency_ms / 1000, 1)} с</b><span>задержка (окно + расчёт ${CH.num(t.inference_ms, 1)} мс)</span></div>
        <div class="kpi"><b>${t.false_activations_per_min == null ? '—' : CH.num(t.false_activations_per_min, 1)}</b><span>ложных срабатываний в минуту</span></div>
      </div>
      ${t.permutation ? `<div class="kpis second">
        <div class="kpi"><b>${t.permutation.p_value == null ? '—' : (t.permutation.p_value < 0.001 ? '< ' + CH.num(0.001, 3) : CH.num(t.permutation.p_value, 3))}</b><span>вероятность получить такой результат случайно · перемешаны ответы (${t.permutation.n_trials} исп.)${t.permutation.null_p95 != null ? ` · 95% шума до ${pct(t.permutation.null_p95)}` : ''}</span></div>
        <div class="kpi"><b>${t.session_stability ? pct(t.session_stability.mean) : '—'}</b><span>стабильность между сеансами${t.session_stability ? ` · худший ${pct(t.session_stability.min)} · ±${CH.num(t.session_stability.std * 100, 0)}` : ' · нужен второй сеанс'}</span></div>
        <div class="kpi"><b>${t.rest && t.rest.false_per_min != null ? CH.num(t.rest.false_per_min, 1) : '—'}</b><span>ложных распознаваний в покое за минуту${t.rest ? ` · доля окон ${pct(t.rest.false_rate)}` : ''}</span></div>
        <div class="kpi"><b>${t.trial_level && t.trial_level.balanced_accuracy != null ? pct(t.trial_level.balanced_accuracy) : '—'}</b><span>по испытаниям (среднее по окнам) · задержка ${CH.num(t.latency_ms / 1000, 1)} с</span></div>
      </div>` : ''}
      <details class="more"><summary>Как посчитано</summary><div class="mut">Алгоритм выбран по кросс-валидации обучающих сеансов; тестовый сеанс для выбора не использовался.</div>
      <div class="mut">Независимая оценка: ${E.esc(d.split)} · обучение ${d.train_windows} окон, тест ${d.test_windows} окон · лучший алгоритм: <b style="color:var(--tx)">${E.esc(r.algorithm_name)}</b>${t.cross_session_bacc != null ? ` · между сеансами ${pct(t.cross_session_bacc)}` : ''}</div></details>
      <div class="res-grid">
        <div class="panel"><div class="panel-t"><span>Матрица ошибок · тест</span></div><canvas id="cmCv"></canvas></div>
        <div class="panel"><div class="panel-t"><span>Сравнение алгоритмов · кросс-валидация по испытаниям</span></div><canvas id="candCv"></canvas></div>
        <div class="panel"><div class="panel-t"><span>Качество по командам</span></div><canvas id="pcCv"></canvas></div>
        ${t.proba_matrix && t.shape_mode ? '<div class="panel"><div class="panel-t"><span>Вероятности классов · среднее по истинному образу</span></div><canvas id="pmCv"></canvas></div>' : ''}
        <div class="panel"><div class="panel-t"><span>Кривая обучения</span></div>${r.learning_curve.length ? '<canvas id="lcCv" role="img" aria-label="Кривая обучения"></canvas><div class="lgd"><span><i style="background:var(--tx3)"></i>на обучающих заданиях</span><span><i style="background:var(--c0)"></i>на отложенных</span><span>пунктир — угадывание; по горизонтали — доля данных</span></div>' : '<div class="empty">Недостаточно испытаний</div>'}</div>
      </div>
      <div class="panel"><div class="panel-t"><span>Проверка честности</span></div><div class="flags">
        ${r.checks.flags.length ? r.checks.flags.map((f) => `<div class="bad">${icon('x')} ${E.esc(f)}</div>`).join('') : `<div class="ok">${icon('check')} Подозрений на мышечную примесь, движения глаз или утечку не найдено.</div>`}
        <div class="mut">Только EMG-диапазон: ${pct(r.checks.emg_probe)} · только низкие частоты (глаза): ${pct(r.checks.eog_probe)} · перемешанные метки: ${pct(r.checks.shuffled_labels)} (нуль ≈ ${pct(r.checks.shuffled_labels_chance != null ? r.checks.shuffled_labels_chance : r.test.chance)}, покой сохранён)${t.artifact_robustness ? ` · на артефактных окнах: ${pct(t.artifact_robustness.balanced_accuracy)} (${t.artifact_robustness.n})` : ''}</div>
      </div></div>`;
    CH.confusion($('#cmCv'), t.confusion, t.classes.map(cn));
    const pm = $('#pmCv'); if (pm) CH.confusion(pm, t.proba_matrix.map((r) => r.map((v) => Math.round(v * 1000))), t.classes.map(cn), false);
    CH.hbars($('#candCv'), cands.map((c) => ({ label: c.name, value: c.cv_bacc, err: c.cv_std || 0, best: c.id === r.best })), { max: 1 });
    CH.hbars($('#pcCv'), t.per_class.flatMap((p) => [{ label: cn(p.class) + ' · F1', value: p.f1 }]), { max: 1 });
    const lc = $('#lcCv'); if (lc) CH.lines(lc, [{ x: r.learning_curve.map((p) => p.fraction * 100), y: r.learning_curve.map((p) => p.train), color: E.css('--tx3'), dots: true }, { x: r.learning_curve.map((p) => p.fraction * 100), y: r.learning_curve.map((p) => p.val), color: E.css('--c0'), dots: true }, { x: [0, 100], y: [1 / t.classes.length, 1 / t.classes.length], color: E.css('--tx2'), dash: [5, 4] }], { ymin: 0, ymax: 1, xmin: 0, xmax: 100, yfmt: (v) => CH.num(v * 100, 0) + '%', xfmt: (v) => v + '%' });
  }
  E.reloadTraining = () => { picked = new Set(); result = null; lastModels = []; lastActive = null; const box = $('#trainRes'); if (box) box.innerHTML = ''; return load(); };
  E.on('view', (v) => { if (v === 'training') E.guard(load)(); });
  E.on('profile', () => E.guard(E.reloadTraining)());
  E.on('theme', () => { if (result && E.view === 'training') showResult(); });
  window.addEventListener('resize', () => { if (result && E.view === 'training') showResult(); });
})();
