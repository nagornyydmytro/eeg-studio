// Дневник состояния: сон, самочувствие, кофеин и заметка — ко дню или к записи. Всё необязательно, на расчёты не влияет.
(function () {
  const E = EEG;
  const D = (E.diary = { rows: [], feel: {} });
  const nf = (v) => (v == null ? '—' : (+v).toLocaleString('ru-RU', { maximumFractionDigits: 1 }));
  const p2 = (v) => String(v).padStart(2, '0');
  D.FIELDS = { sleep_h: 'Сон, часов', feel: 'Самочувствие, 1–5', caffeine: 'Кофеин, чашек' };
  D.day = (t) => { const d = t ? new Date(t * 1000) : new Date(); return `${d.getFullYear()}-${p2(d.getMonth() + 1)}-${p2(d.getDate())}`; };
  const dayName = (s) => new Date(s + 'T12:00').toLocaleDateString('ru-RU', { day: 'numeric', month: 'long', year: 'numeric' });
  D.load = async () => { const r = await E.api('/api/diary'); D.rows = r.entries; D.feel = r.feel; };
  // отметка к записи важнее отметки дня; пустые поля берутся из дня
  D.of = (r) => {
    const own = D.rows.find((e) => e.session === r.session), day = D.rows.find((e) => !e.session && e.day === D.day(r.started));
    if (!own && !day) return null;
    const o = {}; ['sleep_h', 'feel', 'caffeine', 'note'].forEach((k) => { const v = own && own[k] != null && own[k] !== '' ? own[k] : day && day[k]; o[k] = v === '' || v === undefined ? null : v; });
    return o;
  };
  D.text = (e) => (e ? [e.sleep_h != null && `сон ${nf(e.sleep_h)} ч`, e.feel != null && `самочувствие: ${D.feel[e.feel]}`, e.caffeine != null && `кофеин: ${nf(e.caffeine)}`, e.note && `«<span translate="no">${E.esc(e.note)}</span>»`].filter(Boolean).join(', ') : '');

  // форма; day — день, session — запись или null. Возвращает true, если дневник изменился
  D.form = (day, session, title) => new Promise((resolve) => {
    const cur = () => D.rows.find((e) => (e.session || null) === (session || null) && e.day === $('#dyDay').value) || {};
    const m = document.createElement('div'); m.className = 'modal'; m.id = 'dyModal';
    m.innerHTML = `<div class="modal-card small"><h3>${session ? 'Состояние во время записи' : 'Состояние за день'}</h3>${title ? `<p class="mut">${E.esc(title)}</p>` : ''}
      <form class="dy-form"><label><span>День</span><input type="date" id="dyDay" value="${day}" max="${D.day()}" ${session ? 'disabled' : ''}></label>
        <label><span>Сон, часов</span><input type="number" id="dySleep" min="0" max="24" step="0.5" inputmode="decimal"></label>
        <label><span>Самочувствие</span><select id="dyFeel"><option value="">не указано</option>${Object.entries(D.feel).map(([k, v]) => `<option value="${k}">${E.esc(v)}</option>`).join('')}</select></label>
        <label><span>Кофеин, чашек</span><input type="number" id="dyCaf" min="0" max="20" step="0.5" inputmode="decimal"></label>
        <label class="wide"><span>Заметка</span><textarea id="dyNote" rows="3" maxlength="500"></textarea></label>
        <p class="mut wide">Заполните что хотите. Отметки хранятся только на этом компьютере, в профиле участника.</p>
        <div class="mc-actions wide"><button type="button" class="btn ghost" id="dyNo">Отмена</button><button class="btn" id="dyOk">Сохранить</button></div></form></div>`;
    document.body.appendChild(m);
    const fill = () => { const e = cur(); $('#dySleep').value = e.sleep_h ?? ''; $('#dyFeel').value = e.feel ?? ''; $('#dyCaf').value = e.caffeine ?? ''; $('#dyNote').value = e.note || ''; };
    const done = (v) => { document.removeEventListener('keydown', esc); m.remove(); resolve(v); };
    const esc = (e) => { if (e.key === 'Escape') done(false); };
    document.addEventListener('keydown', esc);
    fill(); $('#dyDay').onchange = fill; $('#dyNo').onclick = () => done(false); $('#dySleep').focus();
    $('form', m).onsubmit = E.guard(async (ev) => {
      ev.preventDefault(); const b = $('#dyOk'); b.disabled = true;
      try { D.rows = (await E.api('/api/diary', { day: $('#dyDay').value, session: session || null, sleep_h: $('#dySleep').value, feel: $('#dyFeel').value, caffeine: $('#dyCaf').value, note: $('#dyNote').value })).entries; done(true); E.toast('Отметка сохранена'); } finally { b.disabled = false; }
    });
  });

  // список отметок для «Динамики»; titles: запись -> подпись
  D.panel = (titles) => `<div class="panel auto"><div class="panel-t"><span>Дневник состояния</span><span class="mut">совпадение не означает причину</span></div>
    ${D.rows.length ? `<table class="tb"><thead><tr><th>День</th><th>К чему</th><th>Отметка</th><th></th></tr></thead><tbody>${D.rows.map((e) => `<tr><td>${dayName(e.day)}</td><td>${e.session ? E.esc(titles[e.session] || 'запись') : 'весь день'}</td><td class="brk">${D.text(e)}</td>
      <td><button class="btn ghost sm" data-de="${e.id}">Изменить</button> <button class="btn ghost sm" data-dd="${e.id}">Удалить</button></td></tr>`).join('')}</tbody></table>` : '<div class="flags"><div>Отметок пока нет. Можно записать сон, самочувствие и кофеин за день или к отдельной записи.</div></div>'}
    <div class="flags"><div><button class="btn ghost" id="dyAdd">Отметить день</button></div></div></div>`;
  D.wire = (box, titles, redraw) => {
    const run = (f) => E.guard(async () => { if (await f()) redraw(); });
    const add = $('#dyAdd', box); if (add) add.onclick = run(() => D.form(D.day(), null));
    $$('[data-de]', box).forEach((b) => (b.onclick = run(() => { const e = D.rows.find((x) => x.id === b.dataset.de); return D.form(e.day, e.session, e.session && titles[e.session]); })));
    $$('[data-dd]', box).forEach((b) => (b.onclick = run(async () => { D.rows = (await E.api('/api/diary/' + b.dataset.dd, undefined, 'DELETE')).entries; E.toast('Отметка удалена'); return true; })));
  };
})();
