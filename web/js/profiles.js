// Участники: быстрый выбор в боковой панели и раздел «Участники» — согласие, история, копии, архив, удаление.
(function () {
  const E = EEG;
  let open = false;

  function active() {
    return (E.state && E.state.profile) || { id: 'default', name: 'По умолчанию' };
  }

  function paintBtn() {
    const p = active();
    const name = p.name || 'Профиль';
    $('#profileInitial').textContent = ((E.tr ? E.tr(name) : name).trim()[0] || 'П').toUpperCase();
    $('#profileBtn').title = 'Участник: ' + name; $('#profileBtn').setAttribute('aria-label', 'Участник: ' + name);
  }

  function close() {
    open = false;
    const p = $('#profilePop');
    if (p) p.remove();
  }

  function ask(title, value, okLabel) {
    return new Promise((resolve) => {
      const c = $('#confirmCard');
      $('#confirmModal').classList.remove('hidden');
      c.innerHTML = `<h3 style="margin:0 0 .6rem">${E.esc(title)}</h3>
        <input id="cWord" class="num" style="width:100%;margin:.4rem 0 .8rem" value="${E.esc(value || '')}" maxlength="64" autofocus>
        <div class="mc-actions"><button class="btn ghost" id="cNo">Отмена</button><button class="btn" id="cYes">${E.esc(okLabel || 'OK')}</button></div>`;
      const done = (v) => { $('#confirmModal').classList.add('hidden'); resolve(v); };
      $('#cNo').onclick = () => done(null);
      $('#cYes').onclick = () => done(($('#cWord').value || '').trim());
      $('#cWord').onkeydown = (e) => { if (e.key === 'Enter') $('#cYes').click(); };
      setTimeout(() => { const i = $('#cWord'); if (i) { i.focus(); i.select(); } }, 30);
    });
  }

  const amount = (s) => `${E.plural(s.sessions, 'запись', 'записи', 'записей')}, ${E.plural(s.models, 'модель', 'модели', 'моделей')}, ${E.fmtSize(s.bytes)}`;
  function confirmDel(p, sum) {
    return new Promise((resolve) => {
      const c = $('#confirmCard');
      $('#confirmModal').classList.remove('hidden');
      c.innerHTML = `<h3 style="margin:0 0 .6rem">Удалить участника?</h3>
        <p class="mut" style="line-height:1.5;margin:0 0 .8rem">«${E.who(p.name)}» и все данные (${amount(sum)}) будут удалены без восстановления. Готовые резервные копии останутся.</p>
        <div class="mc-actions"><button class="btn ghost" id="cNo">Отмена</button><button class="btn danger" id="cYes">Удалить</button></div>`;
      $('#cNo').onclick = () => { $('#confirmModal').classList.add('hidden'); resolve(false); };
      $('#cYes').onclick = () => { $('#confirmModal').classList.add('hidden'); resolve(true); };
    });
  }

  E.switchProfile = async (id) => {
    let st;
    for (let k = 0; !st; k++) {  // отчёты этого участника могут ещё считаться: сервер разрешит смену, когда расчёт закончится
      try { st = await E.api('/api/profiles/switch', { id }); } catch (e) { if (e.status !== 409 || k > 11 || !/расчёта/.test(e.source || e.message) || (E.state && E.state.train_running)) throw e; await new Promise((r) => setTimeout(r, 500)); }
    }
    E.applyState(st); paintBtn(); E.emit('profile', st);
    E.toast('Участник: ' + (st.profile && st.profile.name));
  };
  E.newProfile = async () => {
    const name = await ask('Новый участник', '', 'Создать'); if (!name) return null;
    const r = await E.api('/api/profiles', { name }); setPeople(r);
    return r.profile;
  };
  const setPeople = (r) => { if (E.state && E.freshPeople(r)) { E.state.profiles = r.profiles; E.state.profile = r.profiles.find((p) => p.active) || E.state.profile; } };
  // Согласие участника: текст, подтверждение или отзыв. box — куда рисовать, done — что делать после изменения
  let consentText = null;  // загружается один раз: при перерисовке раздела блок не пустеет и нажатие не теряется
  E.consentBox = E.guard(async (box, p, done) => {
    const t = (consentText ||= await E.api('/api/consent')), ok = p.consent && p.consent.given;
    box.innerHTML = `<ul class="cons">${t.text.map((x) => `<li>${E.esc(x)}</li>`).join('')}</ul>${ok ? `<div class="mut">Согласие дано ${new Date(p.consent.at * 1000).toLocaleDateString('ru-RU')}. <button class="lnk" data-no>Отозвать</button></div>`
      : `<label class="switch"><input type="checkbox" data-yes><i></i><span>${p.name && p.name !== 'По умолчанию' ? E.who(p.name) : 'Участник'} прочитал(а) это и соглашается</span></label>`}`;
    const set = (v) => E.guard(async () => { setPeople(await E.api(`/api/profiles/${p.id}/consent`, { given: v })); done && done(); });
    const y = $('[data-yes]', box), n = $('[data-no]', box); if (y) y.onchange = () => { if (y.checked) set(true)(); }; if (n) n.onclick = set(false);
  });

  async function renderPop() {
    close();
    open = true;
    const list = (await E.api('/api/profiles')).profiles.filter((p) => !p.archived);
    const pop = document.createElement('div');
    pop.id = 'profilePop';
    pop.className = 'profile-pop';
    pop.innerHTML = `<div class="profile-pop-h">Кто участвует</div>
      <div class="profile-pop-list">${list.map((p) => `<div class="profile-row ${p.active ? 'on' : ''}"><button class="profile-row-main" data-switch="${p.id}"><span class="profile-row-name">${E.who(p.name)}</span>
        <span class="mut">${p.active ? 'сейчас' : p.consent && p.consent.given ? '' : 'без согласия'}</span></button></div>`).join('')}</div>
      <div class="profile-pop-actions"><button data-act="new">Новый участник</button><button data-act="all">Все участники</button>${E.demo.on() ? '' : '<button data-act="demo">Демонстрация</button>'}</div>`;
    if (E.demo.on()) $('[data-act=new]', pop).remove(); else $('[data-act=demo]', pop).onclick = () => { close(); E.demo.open(); };
    document.body.appendChild(pop);
    const btn = $('#profileBtn').getBoundingClientRect();
    pop.style.left = Math.min(btn.right + 10, window.innerWidth - pop.offsetWidth - 12) + 'px';
    pop.style.bottom = Math.max(12, window.innerHeight - btn.bottom) + 'px';
    $('button', pop).focus();
    $$('[data-switch]', pop).forEach((b) => (b.onclick = E.guard(async () => {
      if (!b.closest('.profile-row').classList.contains('on')) await E.switchProfile(b.dataset.switch);
      close();
    })));
    if ($('[data-act=new]', pop)) $('[data-act=new]', pop).onclick = () => { close(); addPerson(); };
    $('[data-act=all]', pop).onclick = () => { close(); E.show('people'); };
  }
  // новый участник сразу становится выбранным и открывается его согласие
  const addPerson = (E.addPerson = E.guard(async () => {
    const p = await E.newProfile(); if (!p) return;
    await E.switchProfile(p.id); sel = p.id; E.show('people');
  }));

  // ---------- раздел «Участники» ----------
  let sel = null, seq = 0;
  const people = () => (E.state && E.state.profiles) || [];
  const reload = async () => { setPeople(await E.api('/api/profiles')); paintBtn(); };
  const load = E.guard(async () => { await reload(); draw(); });
  function draw() {
    if (E.view !== 'people') return;
    const all = people(), live = all.filter((p) => !p.archived), arch = all.filter((p) => p.archived);
    if (!all.some((p) => p.id === sel)) sel = active().id;
    const row = (p) => `<button class="st-item ${p.id === sel ? 'on' : ''}" data-p="${p.id}" aria-pressed="${p.id === sel}"><span class="t"><span>${E.who(p.name)}</span>${p.active ? '<span class="tag ok">выбран</span>' : ''}</span>
      <span class="s">${p.archived ? 'в архиве' : p.consent && p.consent.given ? 'согласие есть' : 'без согласия'}</span></button>`;
    $('#ppList').innerHTML = live.map(row).join('') + (arch.length ? `<div class="mut pp-arch">Архив</div>${arch.map(row).join('')}` : '');
    $$('[data-p]', $('#ppList')).forEach((b) => (b.onclick = () => { sel = b.dataset.p; draw(); }));
    E.guard(detail)(all.find((p) => p.id === sel));
  }
  // Карточка: сводка по готовым отчётам. Плата, наборы и симулятор переключаются, но не складываются
  const spark = (pts) => {
    if (pts.length < 2) return '<i class="pc-sp"></i>'; const v = pts.map((q) => q.v), lo = Math.min(...v), hi = Math.max(...v), X = (i) => 4 + (i / (v.length - 1)) * 112, Y = (y) => 24 - ((y - lo) / (hi - lo || 1)) * 18, n = v.length - 1;
    return `<svg class="pc-sp" viewBox="0 0 120 30" aria-hidden="true"><path d="M${v.map((y, i) => `${X(i).toFixed(1)} ${Y(y).toFixed(1)}`).join('L')}"/><circle cx="${X(n)}" cy="${Y(v[n])}" r="3"/></svg>`;
  };
  const kindOf = {}, KIND = { device: 'Плата', dataset: 'Наборы данных', simulator: 'Симулятор' };
  async function card(p, still) {
    const box = $('#ppCard'), d = await E.api(`/api/profiles/${p.id}/card`); if (!still() || !box.isConnected || !d.groups.length) return;
    const nf = VZ.nf, day = (t) => new Date(t * 1000).toLocaleDateString('ru-RU', { day: 'numeric', month: 'long' }), cell = (b, t, s = '') => `<div class="pc-c"><b>${b}</b><span>${t}</span>${s ? `<em>${s}</em>` : ''}</div>`;
    const tile = (m) => `<button class="pc-m" ${p.active ? `data-s="${m.session}"` : 'disabled'} title="${E.esc(m.label)}"><span>${m.title}</span><b>${nf(m.value)}<small>${E.esc(m.unit)}</small></b>${spark(m.points || [])}<em>${(m.points || []).length > 1 ? `${E.plural(m.points.length, 'запись', 'записи', 'записей')}, последняя ${day(m.at)}` : day(m.at)}</em></button>`;
    const paint = () => {
      const g = d.groups.find((q) => q.kind === kindOf[p.id]) || d.groups[0], M = [...g.measures, ...(g.neurofeedback ? [{ ...g.neurofeedback, title: 'Лучший подтверждённый нейрофидбэк', label: 'Верных решений в проверке' }] : [])];
      box.innerHTML = `<div class="panel auto pc"><div class="panel-t"><span>Сводка</span>${d.groups.length > 1 ? `<span class="seg sm" role="group" aria-label="Источник данных">${d.groups.map((q) => `<button data-k="${q.kind}" class="${q === g ? 'on' : ''}" aria-pressed="${q === g}">${KIND[q.kind]}</button>`).join('')}</span>` : `<span class="mut">${KIND[g.kind]}</span>`}</div>
        <div class="pc-row">${cell(g.sessions, 'Записей', `всего ${E.fmtDur(g.duration_s)}`)}${cell(g.reports, 'Завершённых опытов', g.kinds > 1 ? `разных: ${g.kinds}` : '')}${cell(g.clear, 'С ясным результатом')}${g.quality == null ? '' : cell(`${g.quality}<small>из 100</small>`, 'Качество сигнала', 'среднее по каналам')}${g.models ? cell(g.models, 'Личных моделей', g.models_ok ? `прошли проверку: ${g.models_ok}` : 'проверку пока не прошли') : ''}</div>
        ${M.length ? `<div class="pc-row pc-ms">${M.map(tile).join('')}</div>` : '<div class="mut pp-pad">Показатели появятся после первого завершённого опыта.</div>'}</div>`;
      $$('[data-k]', box).forEach((b) => (b.onclick = () => { kindOf[p.id] = b.dataset.k; paint(); })); $$('[data-s]', box).forEach((b) => (b.onclick = () => E.openResult(b.dataset.s)));
    };
    paint();
  }
  async function detail(p) {
    const my = ++seq, box = $('#ppDetail'), cur = p.active;
    box.innerHTML = `<div class="rep-head"><div class="st-head"><h2>${E.who(p.name)}</h2><p id="ppSum">&nbsp;</p></div><div class="rep-act">${!cur && !p.archived ? '<button class="btn" id="ppUse">Выбрать</button>' : ''}<button class="btn ghost" id="ppName">Переименовать</button></div></div>
      <div id="ppCard"></div>
      ${cur ? `<div class="panel auto"><div class="panel-t"><span>История</span><span class="mut" id="ppCnt"></span></div><div id="ppHist"><div class="mut pp-pad">Готовлю отчёты…</div></div></div>`
        : `<div class="rep-next"><span>${p.archived ? 'Участник в архиве. Данные сохранены, но выбрать его нельзя, пока он не возвращён.' : 'История и резервные копии открываются у выбранного участника: данные разных людей хранятся раздельно.'}</span></div>`}
      <div class="res-grid"><div class="panel auto"><div class="panel-t"><span>Согласие на запись</span></div><div class="pp-pad" id="ppCons"></div></div>
        <div class="panel auto"><div class="panel-t"><span>${cur ? 'Резервные копии' : 'Данные'}</span></div><div id="ppData"></div></div></div>`;
    const act = (id, fn) => { const b = $('#' + id); if (b) b.onclick = E.guard(fn); };
    act('ppUse', () => E.switchProfile(p.id));
    act('ppName', async () => { const name = await ask('Имя участника', p.name, 'Сохранить'); if (!name || name === p.name) return; setPeople(await E.api('/api/profiles/' + p.id, { name }, 'PATCH')); paintBtn(); draw(); });
    E.consentBox($('#ppCons'), p, draw).then(() => {
      const log = (p.consent && p.consent.log) || []; if (log.length > 1 && my === seq) $('#ppCons').insertAdjacentHTML('beforeend', `<details class="adv"><summary>Все изменения</summary><div class="txt">${[...log].reverse().map((x) => `<div>${E.fmtDate(x.at)}: ${x.given ? 'согласие дано' : 'согласие отозвано'}</div>`).join('')}</div></details>`);
    });
    E.guard(card)(p, () => my === seq);
    if (cur) E.backupBox($('#ppData'), p.id);
    else {
      $('#ppData').innerHTML = `<div class="pp-pad pp-acts">${p.archived ? '<button class="btn ghost" id="ppBack">Вернуть из архива</button><button class="btn danger" id="ppDel">Удалить навсегда</button>' : '<button class="btn ghost" id="ppArch">Убрать в архив</button><div class="mut">Архив скрывает участника из списков, записи остаются. Удалить навсегда можно из архива.</div>'}</div>`;
      const arch = (v) => async () => { setPeople(await E.api(`/api/profiles/${p.id}/archive`, { archived: v })); draw(); };
      act('ppBack', arch(false)); act('ppArch', arch(true));
      act('ppDel', async () => { if (!(await confirmDel(p, await E.api(`/api/profiles/${p.id}/summary`)))) return; const r = await E.api('/api/profiles/' + p.id, undefined, 'DELETE'); sel = null; setPeople(r); draw(); E.toast('Участник и его данные удалены'); });
    }
    const sum = await E.api(`/api/profiles/${p.id}/summary`); if (my !== seq || !$('#ppSum')) return;
    $('#ppSum').textContent = amount(sum) + (sum.last ? `. Последняя запись ${E.fmtDate(sum.last)}` : '');
    if (!cur) return;
    const h = await E.api('/api/history'); if (my !== seq || !$('#ppHist')) return;
    const rows = h.results.slice(0, 12), mixed = new Set(rows.map((r) => r.source_kind)).size > 1; $('#ppCnt').textContent = h.results.length > rows.length ? `последние ${rows.length} из ${h.results.length}` : '';
    $('#ppHist').innerHTML = rows.length ? `<div class="lab-scroll"><table class="tb"><tbody>${rows.map((r) => `<tr><td>${E.fmtDate(r.started)}</td><td><button class="lnk" data-r="${r.session}">${E.esc(r.title)}</button>${mixed ? ` <span class="tag ${r.simulated ? 'sim' : ''}">${E.kindLabel(r.source_kind)}</span>` : ''}</td><td>${E.esc(r.verdict.title)}</td></tr>`).join('')}</tbody></table>${!mixed ? `<div class="mut pp-pad">Источник: ${E.kindLabel(rows[0].source_kind)}</div>` : ''}</div>
      <div class="pp-pad pp-acts row-acts"><button class="btn ghost" data-go="results">Все отчёты</button><button class="btn ghost" data-go="records">Все записи</button><button class="btn ghost" id="ppCsv">${icon('download')}<span>Таблица показателей (CSV)</span></button></div>`
      : `<div class="pp-pad pp-acts"><div class="mut">Отчётов пока нет.${sum.sessions ? ' Записи без отчёта лежат в разделе «Записи».' : ''}</div><button class="btn ghost" data-go="${sum.sessions ? 'records' : 'experiments'}">${sum.sessions ? 'Все записи' : 'Выбрать эксперимент'}</button></div>`;
    $$('[data-r]', $('#ppHist')).forEach((b) => (b.closest('tr').onclick = b.onclick = (ev) => { ev.stopPropagation(); E.openResult(b.dataset.r); }));  // нажимается вся строка, с клавиатуры — название
    act('ppCsv', async () => { const a = document.createElement('a'); a.href = URL.createObjectURL(await (await E.api('/api/history/export')).blob()); a.download = 'eeg-results.csv'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); });
  }
  $('#ppNew').onclick = () => addPerson();

  // Резервные копии: у участника — его копии и создание, в настройках (pid не задан) — все, включая копии удалённых участников
  E.backupBox = E.guard(async (box, pid) => {
    const list = (await E.api('/api/backups')).backups.filter((b) => !pid || b.name.endsWith(`-${pid}.zip`));
    const who = (n) => { const p = people().find((x) => n.endsWith(`-${x.id}.zip`)); return p ? p.name : 'удалённый участник'; };
    if (!box.isConnected) return;
    box.innerHTML = `<div class="pp-pad pp-acts">${pid ? `<button class="btn ghost" data-mk>${icon('download')}<span>Создать копию</span></button>` : ''}<div class="mut">${list.length ? 'Восстановление создаёт нового участника, нынешние данные не меняются.' : 'Копий пока нет.'}</div></div>
      ${list.length ? `<div class="lab-scroll pp-bk"><table class="tb"><tbody>${list.map((b) => `<tr><td>${E.fmtDate(b.created)}</td>${pid ? '' : `<td>${((n) => (n === 'удалённый участник' ? n : E.who(n)))(who(b.name))}</td>`}<td>${E.fmtSize(b.bytes)}</td><td><button class="btn ghost sm" data-v="${E.esc(b.name)}">Проверить</button> <button class="btn ghost sm" data-r="${E.esc(b.name)}">Восстановить</button></td></tr>`).join('')}</tbody></table></div>` : ''}`;
    const wait = (b, t, fn) => E.guard(async () => { const old = b.innerHTML; b.disabled = true; b.textContent = t; try { await fn(); } finally { if (b.isConnected) { b.disabled = false; b.innerHTML = old; } } });
    const mk = $('[data-mk]', box); if (mk) mk.onclick = wait(mk, 'Копирую…', async () => { const r = await E.api('/api/backups', { label: 'вручную' }), v = await E.api('/api/backups/verify', { name: r.name }); E.toast(v.ok ? 'Копия создана и проверена' : 'Копия повреждена, повторите', !v.ok); await E.backupBox(box, pid); });
    $$('[data-v]', box).forEach((b) => (b.onclick = wait(b, 'Проверяю…', async () => { const v = await E.api('/api/backups/verify', { name: b.dataset.v }); E.toast(v.ok ? `Копия цела, файлов: ${v.files}` : 'Копия повреждена', !v.ok); })));
    $$('[data-r]', box).forEach((b) => (b.onclick = wait(b, 'Восстанавливаю…', async () => { await E.api('/api/backups/restore', { name: b.dataset.r }); await reload(); E.toast('Создан новый участник «Восстановлено…»'); draw(); })));
  });
  E.on('view', (v) => { if (v === 'people') load(); });
  E.on('people', () => { if (E.view === 'people') draw(); });

  $('#profileBtn').onclick = (e) => {
    e.stopPropagation();
    if (open) close(); else E.guard(renderPop)();
  };
  document.addEventListener('click', (e) => {
    if (!open) return;
    const pop = $('#profilePop');
    if (pop && !pop.contains(e.target) && e.target !== $('#profileBtn') && !($('#profileBtn').contains(e.target))) close();
  });
  document.addEventListener('keydown', (e) => { if (e.key === 'Escape' && open) close(); });

  function resetCharts() {
    const src = (E.state && E.state.source) || {};
    const nch = src.n_channels || E.nch || 6;
    const fs = src.fs || E.fs || 500;
    E.allocBuf(nch, fs);
    E.spec = []; E.specFreqs = []; E.bands = null; E.psd = null; E.quality = []; E.evMarks = [];
    E.emit('charts_reset');
    window.dispatchEvent(new Event('resize'));
  }

  E.on('people', (m) => { setPeople(m); paintBtn(); });
  E.on('state', paintBtn);
  E.on('hello', (m) => { if (m.state) { E.applyState(m.state); paintBtn(); } });
  E.on('profile', (m) => {
    if (m && m.state) E.applyState(m.state);
    paintBtn(); sel = null; if (E.view === 'people') draw();
    resetCharts();
    if (E.reloadRecords) E.guard(E.reloadRecords)();
    if (E.reloadTraining) E.guard(E.reloadTraining)();
    if (E.view === 'control') E.emit('view', 'control');
  });
  paintBtn();
})();
