// Экран «Лаборатория» (P4–P7): слежение (громкость/курсор) и песочница, изображения и поиск, звук и TRF, наборы данных, нейросети,
// отчёты, резервные копии, импорт. Только данные из API; синтетика всегда помечена. Реального управления здесь нет.
(function () {
  const E = EEG;
  const SECTIONS = [
    ['track', 'Слежение', 'Громкость и курсор: плавная цель, регрессия, песочница'],
    ['vision', 'Изображения', 'Реестр, невиденные идентичности, поиск, геометрия'],
    ['audio', 'Звук', 'Безопасные стимулы, TRF'],
    ['data', 'Наборы данных', 'Версии, замороженные разбиения, импорт'],
    ['nets', 'Нейросети', 'EEGNet, Conformer, энкодер, предобученные'],
    ['reports', 'Отчёты', 'Все запуски, включая отрицательные'],
    ['backup', 'Резервные копии', 'Локальные копии и восстановление'],
  ];
  const SECS = {};
  let sec = 'track', sess = [], sel = new Set(), poll = null, jobPoll = null, regSt = null, sbx = null;
  const D = () => $('#labDetail');
  const tag = (t, c) => `<span class="tag ${c || ''}">${E.esc(t)}</span>`;
  const f3 = (v) => (v == null || Number.isNaN(v) ? '—' : Number(v).toFixed(3));
  const synth = (r) => (r && (r.label === 'СИНТЕТИКА' || r.synthetic) ? '<div class="warnbox ann-sim">Синтетика: данные симулятора, не ЭЭГ человека</div>' : '');
  const ww = (r) => (r && r.warnings && r.warnings.length ? r.warnings.map((w) => `<div class="mut">• ${E.esc(w)}</div>`).join('') : '');
  const pre = (o) => `<div class="lab-pre">${E.esc(JSON.stringify(o, (k, v) => (typeof v === 'number' ? +v.toFixed(4) : v), 1))}</div>`;

  async function load() {
    $('#labList').innerHTML = SECTIONS.map(([k, t, s]) => `<button class="st-item ${k === sec ? 'on' : k === 'backup' ? 'hidden' : ''}" data-k="${k}"><div class="t"><span>${t}</span></div><div class="s">${s}</div></button>`).join('');
    $$('#labList .st-item').forEach((b) => (b.onclick = () => { sec = b.dataset.k; sel.clear(); E.guard(load)(); }));
    sess = (await E.api('/api/sessions')).sessions || [];
    clearInterval(poll); clearInterval(jobPoll);
    await SECS[sec]();
  }

  function picker(filter, hint) {
    const rows = sess.filter(filter || (() => true));
    return `<div class="panel"><div class="panel-t"><span>Записи</span><span class="mut">${hint || ''}</span></div><div class="lab-sess" id="labSess">${rows.length ? rows.map((s) =>
      `<label><input type="checkbox" data-id="${s.id}" ${sel.has(s.id) ? 'checked' : ''}><span>${E.esc(s.title || s.id)}</span>${tag(s.source_kind === 'simulator' ? 'синтетика' : s.source_kind || '?', s.source_kind === 'simulator' ? 'sim' : '')}</label>`).join('') : '<div class="mut">Подходящих записей нет</div>'}</div></div>`;
  }
  function bindPicker() { $$('#labSess input').forEach((i) => (i.onchange = () => (i.checked ? sel.add(i.dataset.id) : sel.delete(i.dataset.id)))); }
  const ids = () => [...sel];
  const need = () => { if (!sel.size) { E.toast('Выберите записи', true); return false; } return true; };
  const isTrack = (s) => (s.experiment && s.experiment.task_kind === 'tracking');

  // ---------------- P4: слежение ----------------
  SECS.track = async function () {
    const info = await E.api('/api/tracking');
    const act = info.active;
    D().innerHTML = `<div class="st-head"><h2>Слежение</h2><p>Цель движется по заданной гладкой траектории, вы мысленно следуете за ней. Это инструкция, а не доказанное содержимое мыслей. Управление Windows недоступно: результат применяется только к виртуальной песочнице.</p></div>
      <div class="panel"><div class="panel-t"><span>Запись</span></div><div class="st-form">
        <label>Режим</label><div class="seg" id="lbMode">${info.modes.map((m, i) => `<button data-m="${m.id}" class="${i ? '' : 'on'}">${E.esc(m.title)}</button>`).join('')}</div>
        <label>Блоков</label><input class="num" id="lbBlocks" type="number" min="1" max="40" value="6">
        <label>Слежение, с</label><input class="num" id="lbTrack" type="number" min="5" max="120" value="30">
        <label>Пауза, с</label><input class="num" id="lbRest" type="number" min="0.5" max="30" value="8">
        <label><input type="checkbox" id="lbFb"> Обратная связь (замкнутый контур, отдельный набор)</label>
        <div><button class="btn sm" id="lbGo">${icon('play')}<span>Начать</span></button> <button class="btn sm ghost" id="lbStop">${icon('stop')}<span>Остановить</span></button> <span class="mut" id="lbMsg"></span></div></div></div>
      <div class="lab-track"><div class="panel"><div class="panel-t"><span>Цель и результат</span><span id="lbPh" class="mut"></span></div><svg id="lbSvg" viewBox="0 0 200 200"></svg></div>
        <div class="panel"><div class="panel-t"><span>Песочница</span>${tag('виртуальная', '')}</div><div class="st-form" id="lbSb"></div></div></div>
      ${picker(isTrack, 'записи слежения')}
      <div class="panel"><div class="panel-t"><span>Обучение и оценка</span></div><div class="st-form"><div><button class="btn sm" id="lbTrain">${icon('chip')}<span>Обучить регрессию</span></button> <span class="mut" id="lbTMsg">Оценка — на последнем сеансе (независимо). Одного сеанса недостаточно.</span></div></div><div id="lbRes"></div></div>
      <div class="panel"><div class="panel-t"><span>Модели регрессии</span><span class="mut">активная: ${act ? E.esc(act) : 'нет'}</span></div><div class="lab-scroll"><table class="lab-tbl"><tr><th>Модель</th><th>Ось</th><th>R²</th><th>MAE</th><th>Вердикт</th><th></th></tr>${info.regressors.map((r) =>
        `<tr><td>${E.esc(r.id)} ${r.label === 'СИНТЕТИКА' ? tag('синтетика', 'sim') : ''}</td><td>${r.dims}</td><td>${f3(r.r2)}</td><td>${f3(r.mae_rel)}</td><td>${r.go ? 'go' : 'no-go'}</td><td><button class="btn sm ghost" data-ap="${r.id}"><span>${act === r.id ? 'Снять' : 'В песочницу'}</span></button></td></tr>`).join('') || '<tr><td colspan="6" class="mut">Моделей нет</td></tr>'}</table></div></div>`;
    bindPicker();
    let mode = info.modes[0].id;
    $$('#lbMode button').forEach((b) => (b.onclick = () => { mode = b.dataset.m; $$('#lbMode button').forEach((x) => x.classList.toggle('on', x === b)); }));
    $('#lbGo').onclick = E.guard(async () => { await E.api('/api/tracking/start', { mode, blocks: +$('#lbBlocks').value, track_s: +$('#lbTrack').value, rest_s: +$('#lbRest').value, feedback: $('#lbFb').checked }); $('#lbMsg').textContent = 'Идёт запись'; });
    $('#lbStop').onclick = E.guard(async () => { await E.api('/api/typing/finish', {}); });
    $('#lbTrain').onclick = E.guard(async () => {
      if (!need()) return;
      $('#lbTMsg').textContent = 'Обучение…';
      const r = await E.api('/api/tracking/train', { sessions: ids() });
      $('#lbTMsg').textContent = ''; $('#lbRes').innerHTML = trackResult(r);
      await E.api('/api/reports', { kind: 'regression', title: 'Слежение', result: r });
    });
    $$('[data-ap]').forEach((b) => (b.onclick = E.guard(async () => { await E.api('/api/tracking/apply', { model_id: act === b.dataset.ap ? null : b.dataset.ap }); E.guard(load)(); })));
    poll = setInterval(E.guard(async () => {
      if (sec !== 'track') return;
      const s = (await E.api('/api/typing')).state;
      if (s && s.kind === 'tracking') regSt = s;
      sbx = await E.api('/api/sandbox'); sandboxUI();
    }), 500);
    sbx = await E.api('/api/sandbox'); sandboxUI();
  };
  function trackResult(r) {
    const rows = Object.entries(r.metrics).map(([k, m]) => `<tr><td>${E.esc(k)}</td><td>${f3(m.mae_rel)}</td><td>${f3(m.rmse_rel)}</td><td>${f3(m.r2)}</td><td>${m.directional_accuracy == null ? '—' : f3(m.directional_accuracy)}</td><td>${m.false_moves_at_rest ? f3(m.false_moves_at_rest.false_rate) : '—'}</td></tr>`).join('');
    return `${synth(r)}<div class="lab-scroll"><table class="lab-tbl"><tr><th>Метод</th><th>MAE</th><th>RMSE</th><th>R²</th><th>Направление</th><th>Ложные в покое</th></tr>${rows}</table></div>
      <div class="st-form"><div>${tag(r.verdict.go ? 'go' : 'no-go', r.verdict.go ? '' : 'warn')} <span class="mut">${E.esc(r.verdict.reason)}</span></div><div class="mut">Оценка: ${E.esc(r.split)}. «reference_last_value» использует правду и показывает потолок, а не результат.</div>
      ${r.discrete_fallback.status === 'ok' ? `<div class="mut">Запасной дискретный вариант: bAcc ${f3(r.discrete_fallback.balanced_accuracy)} (шанс ${f3(r.discrete_fallback.chance)})</div>` : ''}${ww(r)}</div>`;
  }
  function draw() {
    const sv = $('#lbSvg'); if (!sv) return;
    const s = regSt, two = s && s.dims === 2, t = s ? s.target : [0, 0];
    const p = $('#lbPh'); if (p) p.textContent = s ? `${s.phase_title} · ${Math.min(s.item + 1, s.n_items)} из ${s.n_items}` : 'нет активной записи';
    let b = '<rect x="2" y="2" width="196" height="196" rx="10" fill="none" stroke="var(--line-2)"/><path d="M100 8V192M8 100H192" stroke="var(--grid)"/>';
    if (s && s.phase === 'track') b += `<circle cx="${100 + t[0] * 85}" cy="${two ? 100 + t[1] * 85 : 100}" r="7" fill="none" stroke="var(--tx)" stroke-width="2"/>`;
    if (sbx) b += `<circle cx="${8 + sbx.x * 184}" cy="${8 + sbx.y * 184}" r="5" fill="var(--c0)"/><rect x="12" y="188" width="${176 * sbx.volume}" height="4" fill="var(--c0)"/>`;
    sv.innerHTML = b;
  }
  function sandboxUI() {
    const o = $('#lbSb'); if (!o || !sbx) return;
    o.innerHTML = `<div class="mut">Курсор: ${f3(sbx.x)}, ${f3(sbx.y)} · громкость ${f3(sbx.volume)} · обновлений ${sbx.updates}</div><div class="mut">Предсказаний движения в покое (подавлены): ${sbx.moves_at_rest}</div>
      ${sbx.killed ? `<div class="warnbox">Остановлено: ${E.esc(sbx.killed)}</div>` : sbx.stopped ? `<div class="mut">Сторож: ${E.esc(sbx.stopped)}</div>` : ''}<div><button class="btn sm ghost" id="sbReset"><span>Сбросить</span></button></div>`;
    $('#sbReset').onclick = E.guard(async () => { await E.api('/api/sandbox/reset', {}); });
    draw();
  }

  // ---------------- P5: изображения ----------------
  SECS.vision = async function () {
    const a = await E.api('/api/assets');
    D().innerHTML = `<div class="st-head"><h2>Изображения</h2><p>Реестр с лицензиями и защитой от дубликатов. Проверка всегда на идентичностях, которых не было в обучении. Кодировщики CLIP и DINOv2 подключаются только к локальным весам; автозагрузки нет.</p></div>
      <div class="panel"><div class="panel-t"><span>Реестр (${a.assets.length})</span><span class="mut">${a.encoders.map((e) => `${E.esc(e.id)}: ${e.available ? 'есть' : 'нет'}`).join(' · ')}</span></div>
        <div class="lab-assets">${a.assets.map((x) => `<div class="lab-asset">${x.kind === 'file' ? `<img data-asset="${x.id}" alt="">` : EEG.glyph(x.spec)}<span>${E.esc(x.name.slice(0, 22))}</span><span>${E.esc(a.licenses[x.license] || x.license)}</span><label class="check"><input type="checkbox" data-as="${x.id}"><span>В эксперимент</span></label><button class="btn sm ghost" data-del="${x.id}"><span>Удалить</span></button></div>`).join('') || '<div class="mut">Пусто</div>'}</div>
        <div class="st-form"><label>Процедурный стимул</label><input type="text" id="vSpec" placeholder="shape:k=circle;size=0.3;x=0;y=0">
        <label>Файл PNG/JPEG</label><input type="file" id="vFile" accept="image/png,image/jpeg">
        <label>Лицензия файла</label><select id="vLic">${Object.entries(a.licenses).filter(([k]) => k !== 'procedural').map(([k, v]) => `<option value="${k}">${E.esc(v)}</option>`).join('')}</select>
        <label>Категория и идентичность</label><div><input type="text" id="vCat" placeholder="категория"> <input type="text" id="vId" placeholder="идентичность"></div>
        <div><button class="btn sm" id="vAdd">${icon('check')}<span>Добавить</span></button> <button class="btn sm ghost" id="vSplit"><span>Проверить разбиение</span></button> <span class="mut" id="vMsg"></span></div>
        <label>Эксперимент по отмеченным</label><div><select id="vMode"><option value="perception">Просмотр</option><option value="imagery">Представление</option></select> <button class="btn sm" id="vRun">${icon('play')}<span>Начать</span></button> <span class="mut">от 2 до 40 изображений, по 15 показов</span></div></div></div>
      ${picker((s) => s.experiment && ['vision', 'imagination'].includes(s.experiment.direction), 'записи просмотра и воображения изображений')}
      <div class="panel"><div class="panel-t"><span>Анализ</span></div><div class="st-form"><label>Кодировщик</label><select id="vEnc">${a.encoders.map((e) => `<option value="${e.id}" ${e.available ? '' : 'disabled'}>${E.esc(e.id)}${e.available ? '' : ' (нет)'}</option>`).join('')}</select><div>
        <button class="btn sm" id="vRet">Поиск по эмбеддингам</button> <button class="btn sm ghost" id="vSva">Одно испытание и усреднение</button> <button class="btn sm ghost" id="vAttr">Геометрия</button></div>
        <div class="mut">Перенос «восприятие → воображение»: первые отмеченные записи — просмотр, последняя — воображение.</div><div><button class="btn sm ghost" id="vTr">Перенос</button></div></div><div id="vRes"></div></div>`;
    bindPicker();
    const run = (path, body, render) => E.guard(async () => {
      if (!need()) return;
      $('#vRes').innerHTML = '<div class="lab-pre">Расчёт…</div>';
      const r = await E.api(path, body());
      $('#vRes').innerHTML = synth(r) + (render ? render(r) : pre(r)) + ww(r);
      await E.api('/api/reports', { kind: 'vision', title: path.split('/').pop(), result: r });
    });
    const m1 = (m, k) => m[k] ?? m[k.replace('@', '')];
    $('#vRet').onclick = run('/api/vision/retrieval', () => ({ sessions: ids(), n_perm: 200, encoder_id: $('#vEnc').value }), (r) => `<div class="lab-scroll"><table class="lab-tbl"><tr><th>Recall@1</th><th>ДИ 95%</th><th>Шанс</th><th>Медианный ранг</th><th>p перестановок</th><th>Выше шанса</th></tr><tr><td>${f3(r.metrics['recall@1'])}</td><td>${r.metrics['recall@1_ci95'].map(f3).join(' – ')}</td><td>${f3(r.metrics['chance_recall@1'])}</td><td>${r.metrics.median_rank}</td><td>${f3(r.metrics.permutation_p)}</td><td>${r.above_chance_supported ? 'да' : 'нет'}</td></tr></table></div>${pre(r.metrics['controls_recall@1'])}`);
    $('#vSva').onclick = run('/api/vision/single_vs_average', () => ({ sessions: ids(), ks: [1, 3], n_perm: 100 }));
    $('#vAttr').onclick = run('/api/vision/attributes', () => ({ sessions: ids() }), (r) => `<div class="lab-track"><div class="panel"><div class="panel-t"><span>Предсказанная фигура</span></div><div style="padding:.5rem .9rem">${r.prediction.svg}</div></div><div>${pre({ атрибуты: r.attributes, MAE: r.mae_rel, константа: r.baseline_constant_mae_rel, перемешано: r.shuffled_mae_rel, лучше_базы: r.wins_over_baseline })}</div></div>`);
    $('#vTr').onclick = run('/api/vision/transfer', () => { const l = ids(); return { perception: l.slice(0, -1), imagery: l.slice(-1) }; });
    $('#vAdd').onclick = E.guard(async () => {
      const spec = $('#vSpec').value.trim(), f = $('#vFile').files[0];
      const base = { name: spec || (f && f.name) || 'изображение', category: $('#vCat').value || undefined, identity: $('#vId').value || undefined };
      if (spec) await E.api('/api/assets', { ...base, spec });
      else if (f) {
        const bytes = new Uint8Array(await f.arrayBuffer()); let s = ''; bytes.forEach((c) => (s += String.fromCharCode(c)));
        await E.api('/api/assets', { ...base, data: btoa(s), license: $('#vLic').value, category: $('#vCat').value || 'без категории' });
      } else return E.toast('Укажите стимул или файл', true);
      E.guard(load)();
    });
    $('#vRun').onclick = E.guard(async () => {
      const pick = $$('[data-as]:checked').map((i) => i.dataset.as);
      if (pick.length < 2) return E.toast('Отметьте минимум два изображения', true);
      const mode = $('#vMode').value;
      await E.api('/api/vision/run_assets', { assets: pick, mode });
      await E.refresh(); E.show('experiments');
      E.openRun({ id: 'vis_assets', paradigm: mode === 'imagery' ? 'imagery' : 'cued', instruction: mode === 'imagery' ? 'Запомните изображение, затем представляйте его, глядя на крестик' : 'Смотрите на изображение',
        classes: pick.map((id) => { const x = a.assets.find((y) => y.id === id); return { id: 'as_' + id, label: x.name.slice(0, 30), cue: x.name.slice(0, 30), icon: 'dot', glyph: 'asset:id=' + id }; }) });
    });
    $('#vSplit').onclick = E.guard(async () => { const r = await E.api('/api/assets/split', {}); $('#vMsg').textContent = r.leaks.length ? 'Утечка: ' + r.leaks.join('; ') : `Без утечки: обучение ${r.train.length}, тест ${r.test.length}`; });
    $$('[data-del]').forEach((b) => (b.onclick = E.guard(async () => { await E.api('/api/assets/' + b.dataset.del, undefined, 'DELETE'); E.guard(load)(); })));
  };

  // ---------------- P6: звук ----------------
  SECS.audio = async function () {
    D().innerHTML = `<div class="st-head"><h2>Звук</h2><p>Громкость ограничена (пик не выше −12 dBFS), края плавные. Слышимый звук, воображаемый звук и внутренняя речь — разные наборы данных. Эксперименты запускаются из раздела «Исследования».</p></div>
      <div class="panel"><div class="panel-t"><span>Предпрослушивание</span></div><div class="st-form"><label>Стимул</label><input type="text" id="aSpec" value="melody:n=60,64,67,64;timbre=sine">
        <div><button class="btn sm" id="aPlay">${icon('play')}<span>Проверить и воспроизвести</span></button> <span class="mut" id="aMsg"></span></div></div></div>
      ${picker((s) => s.experiment && s.experiment.direction === 'audio', 'записи прослушивания')}
      <div class="panel"><div class="panel-t"><span>TRF: огибающая звука</span></div><div class="st-form"><div><button class="btn sm" id="aTrf">Рассчитать</button> <span class="mut">Сравнение с контролями «сдвинутый звук» и «только время».</span></div></div><div id="aRes"></div></div>`;
    bindPicker();
    $('#aPlay').onclick = E.guard(async () => {
      const spec = $('#aSpec').value.trim();
      const r = await E.api('/api/stimuli/check?spec=' + encodeURIComponent(spec));
      $('#aMsg').textContent = r.audio ? (r.audio.safe ? 'безопасно' + (r.audio.peak_dbfs != null ? ', пик ' + r.audio.peak_dbfs.toFixed(1) + ' dBFS' : '') : 'ПРЕВЫШЕН предел громкости') : 'не звуковой стимул';
      if (r.audio && r.audio.safe) E.playStim(spec);
    });
    $('#aTrf').onclick = E.guard(async () => {
      if (!need()) return;
      $('#aRes').innerHTML = '<div class="lab-pre">Расчёт…</div>';
      const r = await E.api('/api/audio_stim/trf', { sessions: ids() });
      $('#aRes').innerHTML = synth(r) + `<div class="lab-scroll"><table class="lab-tbl"><tr><th>Пирсон</th><th>Сдвинутый звук (p95)</th><th>Только время</th><th>p</th><th>Поддержано</th></tr><tr><td>${f3(r.pearson)}</td><td>${f3(r.controls.shifted_audio_p95)}</td><td>${f3(r.controls.time_only)}</td><td>${f3(r.permutation_p)}</td><td>${r.supported ? 'да' : 'нет'}</td></tr></table></div><div class="mut">${E.esc(r.note)}</div>${ww(r)}`;
      await E.api('/api/reports', { kind: 'trf', title: 'TRF', result: r });
    });
  };

  // ---------------- P7: наборы ----------------
  SECS.data = async function () {
    const d = await E.api('/api/datasets'), mo = await E.api('/api/import/moabb');
    D().innerHTML = `<div class="st-head"><h2>Наборы данных</h2><p>Набор — неизменяемая версия с замороженным разбиением целыми сеансами. Тест не используется для выбора модели; каждое обращение к нему журналируется.</p></div>
      ${picker(null, 'сеансы набора')}
      <div class="panel"><div class="panel-t"><span>Создать набор</span></div><div class="st-form"><label>Название</label><input type="text" id="dName" maxlength="60"><div><button class="btn sm" id="dMk">${icon('check')}<span>Создать версию</span></button> <span class="mut" id="dMsg"></span></div></div></div>
      <div class="panel"><div class="panel-t"><span>Версии (${d.datasets.length})</span></div><div class="lab-scroll"><table class="lab-tbl"><tr><th>Название</th><th>Версия</th><th>Сеансов</th><th>Источник</th><th>Обращений к тесту</th><th></th></tr>${d.datasets.map((m) =>
        `<tr><td>${E.esc(m.name)}</td><td>${m.version}</td><td>${m.sessions.length}</td><td>${E.esc(m.source_kind)}</td><td>${m.test_accesses}</td><td><button class="btn sm ghost" data-vf="${m.id}"><span>Проверить</span></button></td></tr>`).join('') || '<tr><td colspan="6" class="mut">Наборов нет</td></tr>'}</table></div></div>
      <div class="panel"><div class="panel-t"><span>Импорт</span><span class="mut">${E.esc(mo.note)}</span></div><div class="st-form"><label>Путь к файлу или папке</label><input type="text" id="iPath" placeholder="C:\\data\\subject.edf">
        <label>Вид</label><select id="iKind"><option value="file">Файл EDF, BDF, BrainVision, EEGLAB, XDF</option><option value="csv">Таблица CSV</option><option value="bids">BIDS (папка)</option><option value="moabb">MOABB (папка локального экспорта)</option><option value="counts">Сырые отсчёты (npz/csv)</option><option value="">CSV Chords или NPZ проекта</option></select>
        <label>Лицензия</label><select id="iLic">${['cc0', 'cc-by', 'cc-by-sa', 'cc-by-nc', 'public-domain', 'odc-by', 'own', 'other-documented'].map((l) => `<option>${l}</option>`).join('')}</select>
        <label>Происхождение</label><input type="text" id="iSrc" maxlength="200" placeholder="название набора или ссылка"><label>Частота (для отсчётов и таблиц), Гц</label><input class="num" id="iFs" type="number" value="250">
        <label data-k="csv">Единица таблицы</label><select id="iUnit" data-k="csv"><option value="">неизвестна</option><option value="uv">мкВ</option><option value="mv">мВ</option><option value="counts">отсчёты АЦП</option></select>
        <label data-k="csv">Столбцы (пусто: все)</label><input type="text" id="iCols" data-k="csv" maxlength="400" placeholder="C3=2, C4=3">
        <div><button class="btn sm" id="iGo">${icon('download')}<span>Импортировать</span></button> <span class="mut">Записи получают источник «набор данных» и не смешиваются с личными.</span></div></div></div>`;
    bindPicker();
    $('#dMk').onclick = E.guard(async () => { if (!need()) return; const m = await E.api('/api/datasets', { name: $('#dName').value.trim(), sessions: ids() }); $('#dMsg').textContent = `версия ${m.version}`; E.guard(load)(); });
    $$('[data-vf]').forEach((b) => (b.onclick = E.guard(async () => { const r = await E.api(`/api/datasets/${b.dataset.vf}/verify`); E.toast(r.ok ? 'Набор цел, утечек нет' : r.problems.join('; '), !r.ok); })));
    const kind = () => { const t = $('#iKind').value === 'csv'; $$('[data-k=csv]', D()).forEach((x) => x.classList.toggle('hidden', !t)); $('#iFs').value = t ? '' : 250; }; $('#iKind').onchange = kind; kind();
    $('#iGo').onclick = E.guard(async () => {
      const k = $('#iKind').value;
      await E.api('/api/import' + (k ? '/' + k : ''), { path: $('#iPath').value.trim(), license: $('#iLic').value, source: $('#iSrc').value.trim(), fs: +$('#iFs').value, ...(k === 'csv' ? { unit: $('#iUnit').value, columns: $('#iCols').value } : {}) });
      E.toast('Импортировано'); E.guard(load)();
    });
  };

  // ---------------- P7: нейросети ----------------
  SECS.nets = async function () {
    const n = await E.api('/api/nets');
    const st = n.status;
    D().innerHTML = `<div class="st-head"><h2>Нейросети</h2><p>Обучение идёт в отдельном окружении (.venv-ml). Сеть — исследовательский кандидат: сравнивается с классическим методом на том же независимом разбиении. Применение сетей в реальном времени не предусмотрено.</p></div>
      <div class="panel"><div class="panel-t"><span>Окружение</span>${tag(st.available ? 'готово' : 'недоступно', st.available ? '' : 'warn')}</div><div class="st-form"><div class="mut">${st.available ? `torch ${E.esc(st.torch)} · ${st.cuda ? 'видеокарта: ' + E.esc(st.gpu) : 'только CPU'}` : E.esc(st.reason || '')}</div></div></div>
      ${picker(null, 'обучающие записи')}
      <div class="panel"><div class="panel-t"><span>Запуск</span></div><div class="st-form"><label>Архитектура</label><div class="seg" id="nArch"><button class="on" data-a="eegnet">EEGNet</button><button data-a="conformer">Conformer</button></div>
        <label>Эпох</label><input class="num" id="nEp" type="number" min="1" max="200" value="30">
        <div><button class="btn sm" id="nTr" ${st.available ? '' : 'disabled'}>Обучить</button> <button class="btn sm ghost" id="nBn" ${st.available ? '' : 'disabled'}>Бенчмарк</button>
        <button class="btn sm ghost" id="nFs" ${st.available ? '' : 'disabled'}>Энкодер и мало примеров</button> <button class="btn sm ghost" id="nCo" ${st.available ? '' : 'disabled'}>Непрерывное обучение</button> <span class="mut" id="nMsg"></span> <button class="btn sm ghost hidden" id="nStop"><span>Остановить</span></button></div>
        <div class="mut">Непрерывное обучение: первая отмеченная запись — старая, остальные — новые.</div></div><div id="nRes"></div></div>
      <div class="panel"><div class="panel-t"><span>Предобученные модели</span></div><div class="lab-scroll"><table class="lab-tbl"><tr><th>Модель</th><th>Лицензия</th><th>Каналы</th><th>Статус</th></tr>${n.pretrained.map((m) =>
        `<tr><td>${E.esc(m.name)}</td><td>${E.esc(m.license)}</td><td>${E.esc(m.channels_required)}</td><td>${m.eligible ? 'допустима' : E.esc(m.reasons.join('; '))}</td></tr>`).join('')}</table></div></div>`;
    bindPicker();
    let arch = 'eegnet';
    $$('#nArch button').forEach((b) => (b.onclick = () => { arch = b.dataset.a; $$('#nArch button').forEach((x) => x.classList.toggle('on', x === b)); }));
    const strip = (r) => { const c = { ...r }; delete c.job_dir; if (c.run) { c.run = { ...c.run }; delete c.run.history; } return c; };
    const start = (body) => E.guard(async () => {
      const { id } = await E.api('/api/jobs', body());
      $('#nMsg').textContent = 'Выполняется…';
      const stop = $('#nStop'); stop.classList.toggle('hidden', body().kind !== 'net_train');
      stop.onclick = E.guard(async () => { await E.api(`/api/jobs/${id}/cancel`, {}); $('#nMsg').textContent = 'Останавливается после текущей эпохи…'; });
      clearInterval(jobPoll);
      jobPoll = setInterval(E.guard(async () => {
        const j = await E.api('/api/jobs/' + id);
        if (j.status === 'running') return;
        clearInterval(jobPoll); $('#nMsg').textContent = ''; stop.classList.add('hidden');
        if (j.status === 'cancelled') { E.toast('Обучение остановлено, отчёт не создан'); return; }
        $('#nRes').innerHTML = j.error ? `<div class="warnbox">${E.esc(j.error)}</div>` : synth(j.result) + pre(strip(j.result)) + ww(j.result);
      }), 1500);
    });
    $('#nTr').onclick = E.guard(async () => { if (need()) await start(() => ({ kind: 'net_train', sessions: ids(), arch, epochs: +$('#nEp').value }))(); });
    $('#nBn').onclick = start(() => ({ kind: 'net_benchmark', arch }));
    $('#nFs').onclick = E.guard(async () => { if (need()) await start(() => ({ kind: 'few_shot', sessions: ids(), pretrain: ids(), ks: [3, 8] }))(); });
    $('#nCo').onclick = E.guard(async () => { if (ids().length < 2) return E.toast('Нужно не меньше двух записей', true); await start(() => ({ kind: 'continual', old: ids().slice(0, 1), new: ids().slice(1) }))(); });
  };

  // ---------------- P7: отчёты и копии ----------------
  SECS.reports = async function () {
    const r = await E.api('/api/reports');
    const s = r.summary.by_verdict, nm = { positive: 'поддержан', negative: 'не поддержан', not_tested: 'не проверено' };
    D().innerHTML = `<div class="st-head"><h2>Отчёты</h2><p>Каждый запуск сохраняется, включая отрицательные результаты. Всего ${r.summary.total}${r.summary.synthetic ? `, из них синтетических ${r.summary.synthetic}` : ''}. ${Object.entries(s).map(([k, v]) => `${nm[k] || k}: ${v}`).join(' · ')}</p></div>
      <div class="panel"><div class="lab-scroll"><table class="lab-tbl"><tr><th>Дата</th><th>Вид</th><th>Название</th><th>Вердикт</th><th>Основание</th><th>Источник</th></tr>${r.reports.map((x) =>
        `<tr><td>${new Date(x.created * 1000).toLocaleString('ru')}</td><td>${E.esc(x.kind)}</td><td>${E.esc(x.title)}</td><td>${nm[x.verdict] || x.verdict}</td><td>${E.esc(x.verdict_reason || '')}</td><td>${x.synthetic ? tag('синтетика', 'sim') : E.esc(x.source_kind || '')}</td></tr>`).join('') || '<tr><td colspan="6" class="mut">Отчётов нет</td></tr>'}</table></div></div>`;
  };
  SECS.backup = async function () {
    const b = await E.api('/api/backups');
    D().innerHTML = `<div class="st-head"><h2>Резервные копии</h2><p>Копия активного профиля (записи, модели, наборы, отчёты) в папку data/backups. Облака нет. Восстановление создаёт новый профиль и ничего не перезаписывает.</p></div>
      <div class="panel"><div class="st-form"><div><button class="btn sm" id="bkMk">${icon('download')}<span>Создать копию</span></button> <span class="mut" id="bkMsg"></span></div></div>
      <div class="lab-scroll"><table class="lab-tbl"><tr><th>Копия</th><th>Размер</th><th></th></tr>${b.backups.map((x) => `<tr><td>${E.esc(x.name)}</td><td>${(x.bytes / 1048576).toFixed(1)} МБ</td><td><button class="btn sm ghost" data-v="${E.esc(x.name)}"><span>Проверить</span></button> <button class="btn sm ghost" data-r="${E.esc(x.name)}"><span>Восстановить</span></button></td></tr>`).join('') || '<tr><td colspan="3" class="mut">Копий нет</td></tr>'}</table></div></div>`;
    $('#bkMk').onclick = E.guard(async () => { $('#bkMsg').textContent = 'Копирование…'; const r = await E.api('/api/backups', {}); $('#bkMsg').textContent = `${r.files} файлов`; E.guard(load)(); });
    $$('[data-v]').forEach((x) => (x.onclick = E.guard(async () => { const r = await E.api('/api/backups/verify', { name: x.dataset.v }); E.toast(r.ok ? `Копия цела (${r.files} файлов)` : 'Повреждены: ' + r.corrupt.join(', '), !r.ok); })));
    $$('[data-r]').forEach((x) => (x.onclick = E.guard(async () => { await E.api('/api/backups/restore', { name: x.dataset.r }); E.toast('Создан новый профиль «Восстановлено»'); })));
  };

  E.on('typing_state', (m) => { if (E.view === 'lab' && sec === 'track' && m.kind === 'tracking') { regSt = m; draw(); } });
  E.on('view', (v) => { if (v === 'lab') E.guard(load)(); else { clearInterval(poll); clearInterval(jobPoll); } });
  E.on('profile', () => { if (E.view === 'lab') { sel.clear(); E.guard(load)(); } });
})();
