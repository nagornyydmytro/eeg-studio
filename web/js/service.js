// Обслуживание студии без терминала: копии всех участников, прежняя версия, завершение, записи, спасённые после сбоя.
(function () {
  const E = EEG;
  const ask = (title, text, yes, danger) => new Promise((resolve) => {
    const m = $('#confirmModal'), done = (v) => { m.classList.add('hidden'); resolve(v); };
    $('#confirmCard').innerHTML = `<h3 style="margin:0 0 .6rem">${E.esc(title)}</h3><p class="mut" style="line-height:1.5;margin:0 0 .8rem">${E.esc(text)}</p>
      <div class="mc-actions"><button class="btn ghost" id="cNo">Отмена</button><button class="btn ${danger ? 'danger' : ''}" id="cYes">${E.esc(yes)}</button></div>`;
    m.classList.remove('hidden'); $('#cNo').onclick = () => done(false); $('#cYes').onclick = () => done(true); $('#cNo').focus();
  });
  const cap = (s) => (s ? s[0].toUpperCase() + s.slice(1) : '');
  const row = (t, d, btn = '') => `<div class="set-row"><div><b>${t}</b><span>${d}</span></div>${btn}</div>`;

  // Что сказать о ежедневных копиях: последняя удачная и у кого копия не получилась
  E.backupText = (m) => {
    const b = m.backups, bad = b.people.filter((p) => p.state === 'error');
    if (b.running) return 'Копия создаётся сейчас.';
    if (m.disk.low) return m.disk.message + '.';
    if (bad.length) return `Не получилась копия: ${bad.map((p) => p.name + (p.message ? ` (${p.message})` : '')).join(', ')}.`;
    return b.last_ok ? `Последняя: ${E.fmtDate(b.last_ok)}. Студия копирует данные сама раз в сутки и хранит последние ${b.keep}.` : 'Копий ещё нет. Студия создаст их сама, когда появятся данные и не будет идти опыт.';
  };

  E.serviceBox = E.guard(async (box) => {
    const [m, v] = await Promise.all([E.api('/api/maintenance'), E.api('/api/maintenance/versions')]); if (!box.isConnected) return;
    const back = [...(v.latest ? [{ ...v.latest, newest: true }] : []), ...v.targets], good = back.filter((t) => !t.problem), can = v.available && m.can_shutdown && good.length;
    const why = !m.can_shutdown ? 'Доступно, когда студия открыта ярлыком.' : cap(v.reason) + '.';
    box.innerHTML = `<div class="set-list">
      ${row('Копии данных', E.esc(E.backupText(m)), '<button class="btn ghost sm" id="svBk">Скопировать сейчас</button>')}
      ${row('Другая версия программы', can ? 'Вернуть прежнюю версию, если новая работает хуже. Записи и участники сохранятся, перед сменой делается копия.' : E.esc(why),
        can ? `<div class="pp-acts row-acts"><select id="svVer" aria-label="Версия">${good.map((t) => `<option value="${E.esc(t.ref)}">${t.newest ? 'Самая новая' : 'от ' + E.esc(t.date.split('-').reverse().join('.')) + ', ' + E.esc(t.commit.slice(0, 7))}</option>`).join('')}</select><button class="btn ghost sm" id="svGo">Перейти</button></div>` : '')}
      ${m.can_shutdown ? row('Завершить работу студии', 'Закрытие окна не останавливает программу. Эта кнопка останавливает её полностью.', '<button class="btn ghost sm" id="svOff">Завершить</button>') : ''}</div>
      <div class="pp-pad"><details class="adv" id="svDiag"><summary>Технические сведения</summary><dl class="st-spec"></dl></details></div>`;
    const act = (id, fn) => { const b = $('#' + id, box); if (b) b.onclick = E.guard(async () => { b.disabled = true; try { await fn(b); } finally { b.disabled = false; } }); };
    act('svBk', async (b) => {
      b.textContent = 'Копирую…';
      try { const r = Object.values((await E.api('/api/maintenance/backup', {})).people), bad = r.find((x) => x.state === 'error' || x.state === 'postponed'); E.toast(bad ? 'Не все копии созданы: ' + bad.message : r.some((x) => x.state === 'ok') ? 'Копии созданы' : r.some((x) => x.file) ? 'Новых данных нет, прежние копии актуальны' : 'Копировать пока нечего', !!bad); }
      finally { if (box.isConnected) { E.serviceBox(box); if ($('#setBk')) E.backupBox($('#setBk')); } }
    });
    act('svGo', async () => {
      const ref = $('#svVer').value, name = $('#svVer').selectedOptions[0].textContent;
      if (!(await ask('Сменить версию программы?', `Будет установлена версия: ${name}. Студия закроется, скопирует данные и откроется снова. Это занимает около минуты.`, 'Сменить'))) return;
      await E.api('/api/maintenance/version', { ref, confirm: true }); E.netBar('Меняю версию. Студия откроется сама, ничего не нажимайте.');
    });
    act('svOff', async () => {
      if (!(await ask('Завершить работу студии?', 'Все данные уже сохранены. Снова открыть студию можно ярлыком.', 'Завершить'))) return;
      await E.api('/api/maintenance/shutdown', {}); E.restarted = true;  // страница больше не пробует подключиться
      E.netBar('Студия остановлена. Это окно можно закрыть.');
    });
    $('#svDiag', box).ontoggle = E.guard(async (e) => {
      if (!e.target.open) return; const d = await E.api('/api/maintenance/diagnostics'), h = Math.floor(d.uptime_s / 3600);
      const rows = [['Работает', `${h ? h + ' ч ' : ''}${Math.floor(d.uptime_s / 60) % 60} мин`], ['Память', d.memory_mb == null ? '—' : Math.round(d.memory_mb) + ' МБ'], ['Свободно на диске', String(m.disk.free_gb).replace('.', ',') + ' ГБ'],
        ['Перезапуски после сбоя', m.watchdog.on ? m.watchdog.restarts : 'слежение выключено'], ['Потеряно отсчётов', d.source ? d.source.lost : '—'], ['Ошибки', d.errors.length ? d.errors.length + ', подробности в журнале data/server.log' : 'нет'], ['Папка копий', m.backups.folder]];
      $('dl', e.target).innerHTML = rows.map(([k, x]) => `<dt>${k}</dt><dd class="path" translate="no">${E.esc(String(x))}</dd>`).join('');
    });
  });

  // Записи, прерванные сбоем: сообщение стоит на главной, пока его не закроют
  E.recoveredBox = async (box) => {
    const r = (await E.api('/api/maintenance')).recovered; if (!box || !box.isConnected) return;
    box.innerHTML = r.length ? `<div class="rep-next"><span>${r.slice(-3).map((x) => `${E.esc(x.profile)}. ${E.esc(x.text)}`).join('<br>')}${r.length > 3 ? `<br><span class="mut">И ещё: ${r.length - 3}</span>` : ''}</span><button class="btn ghost" id="svAck">Понятно</button></div>` : '';
    if (r.length) $('#svAck', box).onclick = E.guard(async () => { await E.api('/api/maintenance/recovered/ack', {}); box.innerHTML = ''; });
  };
})();
