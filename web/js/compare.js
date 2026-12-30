// «Результаты» → «Сравнение»: несколько записей рядом. Что можно сопоставлять, решает сервер (compare.py), здесь выбор и показ.
(function () {
  const E = EEG;
  const key = (r) => r.profile + '/' + r.session, day = (r) => E.diary.day(r.started);
  let rows = [], max = 8, people = false, pick = [], res = null, seq = 0;
  const F = { title: '', day: '', name: '', montage: '', version: '' };
  const NAME = { title: 'Эксперимент', day: 'День', name: 'Участник', montage: 'Схема', version: 'Методика' };
  const val = (r, k) => (k === 'day' ? day(r) : k === 'version' ? `${r.method} v${r.version}` : k === 'montage' ? r.montage || '-' : r[k]);
  const same = (r, q) => r.source_kind === q.source_kind && !!r.simulated === !!q.simulated;

  // методика словами: опыты, которые по ней считаются, и её версия
  E.methodName = (rs) => { const t = [...new Set(rs.map((r) => r.title))], v = rs[0].version; return t.length > 1 ? `${t[0]} и похожие, версия ${v}` : `${t[0]}, версия ${v}`; };
  E.compareReset = () => { pick = []; res = null; people = false; Object.keys(F).forEach((k) => (F[k] = '')); };
  E.compareWith = (sid) => { E.compareReset(); pick = [((E.state.profile || {}).id || 'default') + '/' + sid]; };  // из отчёта: эта запись уже отмечена
  E.compareTab = async (box, U) => {
    const my = ++seq; box.innerHTML = '<div class="empty">Загружаю список…</div>';
    const d = await E.api('/api/compare?people=' + people); if (my !== seq || !U.on()) return;
    rows = d.rows; max = d.max; pick = pick.filter((k) => rows.some((r) => key(r) === k));
    if (rows.length < 2 && !people && (E.state.profiles || []).filter((p) => !p.archived).length < 2) { box.innerHTML = E.empty('flask', 'Сравнивать пока нечего', 'Нужны хотя бы две записи с отчётом.', null, ['К экспериментам', 'experiments']); return; }
    box.innerHTML = `<div class="st-grid cp"><div class="st-list" id="cmList"></div><div class="st-detail" id="cmView"></div></div>`;
    list(U); await show(U);
  };

  function list(U) {
    const box = $('#cmList'), at = box.scrollTop, first = rows.find((r) => key(r) === pick[0]);
    const label = (k, v) => (k === 'version' ? E.methodName(rows.filter((r) => val(r, k) === v)) : k === 'day' ? new Date(v + 'T12:00').toLocaleDateString('ru-RU') : k === 'montage' ? U.mname(v === '-' ? '' : v) : v);
    const seen = rows.filter((r) => Object.keys(F).every((k) => !F[k] || String(val(r, k)) === F[k]));
    box.innerHTML = `<div class="mut">Отметьте от двух до ${max} записей.</div>
      <label class="check"><input type="checkbox" id="cmPeople" ${people ? 'checked' : ''}><span>Показать записи других участников</span></label>
      <div class="cm-f">${Object.keys(F).filter((k) => k !== 'name' || people).map((k) => { const o = [...new Set(rows.map((r) => String(val(r, k))))];
        return `<label class="sel"><span>${NAME[k]}</span><select data-f="${k}"><option value="">Все</option>${o.map((v) => `<option value="${E.esc(v)}" ${F[k] && v === F[k] ? 'selected' : ''}>${E.esc(label(k, v))}</option>`).join('')}</select></label>`; }).join('')}</div>
      ${seen.map((r) => { const on = pick.includes(key(r)), off = !on && ((first && !same(first, r)) || pick.length >= max);
        return `<label class="st-item cm ${on ? 'on' : ''} ${off ? 'off' : ''}" ${off ? `title="${pick.length >= max ? 'Больше записей добавить нельзя' : 'Другой источник сигнала: вместе не сравниваются'}"` : ''}><input type="checkbox" data-k="${E.esc(key(r))}" ${on ? 'checked' : ''} ${off ? 'disabled' : ''}>
          <span><span class="t">${E.esc(r.title)}<span class="tag ${r.simulated ? 'warn sim' : ''}">${E.kindLabel(r.source_kind)}</span></span><span class="s">${U.when(r.started)}${people ? ' · ' + E.who(r.name) : ''} · ${E.esc(U.mname(r.montage))}, версия методики ${r.version}</span></span></label>`; }).join('') || '<div class="mut">По этим условиям записей нет.</div>'}
      ${pick.length ? '<button class="btn ghost" id="cmClear">Снять выбор</button>' : ''}`;
    box.scrollTop = at;
    $('#cmPeople').onchange = E.guard(async (e) => { people = e.target.checked; F.name = ''; await E.compareTab(box.closest('#resBody'), U); });
    $$('[data-f]', box).forEach((s) => (s.onchange = () => { F[s.dataset.f] = s.value; list(U); }));
    $$('[data-k]', box).forEach((c) => (c.onchange = E.guard(async () => { pick = c.checked ? [...pick, c.dataset.k] : pick.filter((k) => k !== c.dataset.k); list(U); const n = $$('[data-k]', box).find((x) => x.dataset.k === c.dataset.k); if (n) n.focus(); await show(U); })));
    const cl = $('#cmClear'); if (cl) cl.onclick = () => { pick = []; list(U); E.guard(show)(U); };
  }

  async function show(U) {
    const v = $('#cmView'), my = ++seq; U.charts(null);
    if (pick.length < 2) { res = null; v.innerHTML = E.empty('flask', 'Выберите записи слева', 'Показатели встанут рядом, графики — на одну шкалу.'); return; }
    res = await E.api('/api/compare', { people, items: pick.map((k) => { const i = k.indexOf('/'); return { profile: k.slice(0, i), session: k.slice(i + 1) }; }) });
    if (my !== seq || !v.isConnected) return;
    const R = res.rows, I = res.info, c = (i) => `var(--c${i % 6})`, sw = (i) => `<i class="cm-dot ${i > 5 ? 'alt' : ''}" style="background:${c(i)}"></i>`;
    const mine = R.every((r) => r.profile === ((E.state.profile || {}).id || 'default')); let extra = null;
    const names = new Set(R.map((r) => r.profile)).size > 1, titles = new Set(R.map((r) => r.title)).size > 1;
    const head = (r, i) => `${sw(i)}${i + 1}. ${U.when(r.started)}${names ? '<br>' + E.who(r.name) : ''}${titles ? '<br>' + E.esc(r.title) : ''}`;
    const bars = (m) => { const x = R.map((r) => r.metrics[m]), top = Math.max(...x.map((q) => Math.abs(q || 0))) || 1;
      return `<div class="cm-m"><b>${I[m].label}${I[m].unit ? ', ' + I[m].unit : ''}</b>${x.map((q, i) => `<div class="cm-b"><span>${i + 1}</span><div class="track"><i style="width:${q == null ? 0 : 100 * Math.abs(q) / top}%;background:${c(i)}"></i></div><span>${U.nf(q)}</span></div>`).join('')}</div>`; };
    v.innerHTML = `${R[0].simulated ? '<div class="warnbox ann-sim">Синтетика: данные симулятора, не ЭЭГ человека</div>' : ''}
      ${res.warnings.length ? `<div class="panel auto"><div class="panel-t"><span>Что мешает сравнению</span></div><div class="flags">${res.warnings.map((w) => `<div class="bad">${E.esc(w)}</div>`).join('')}</div></div>` : ''}
      <div class="panel auto cm-t"><div class="panel-t"><span>Показатели рядом</span></div><table class="tb"><thead><tr><th></th>${R.map((r, i) => `<th>${head(r, i)}</th>`).join('')}</tr></thead><tbody>
        ${[['Вывод', (r) => E.esc(r.verdict.title)], ['Схема', (r) => E.esc(U.mname(r.montage))], ['Методика', (r) => `версия ${r.version}`], ['Пригодных окон', (r) => (r.epochs ? `${r.epochs.clean} из ${r.epochs.total}` : '—')], ['Потеряно отсчётов', (r) => (r.lost_pct == null ? '—' : U.nf(r.lost_pct) + ' %')],
          ...res.metrics.map((m) => [I[m].label + (I[m].unit ? ', ' + I[m].unit : ''), (r) => U.nf(r.metrics[m])])].map(([t, f]) => `<tr><td>${t}</td>${R.map((r) => `<td>${f(r)}</td>`).join('')}</tr>`).join('')}</tbody></table></div>
      ${res.curves ? `<div class="panel"><div class="panel-t"><span>${E.esc(res.curves.title)}</span><span class="mut">${res.curves.log ? `${E.esc(res.curves.unit)}²/Гц, логарифмическая шкала` : E.esc(res.curves.sub)}</span></div><canvas id="cmCv" class="cm-cv"></canvas><div class="lgd">${R.map((r, i) => `<span>${sw(i)}${i + 1}. ${U.when(r.started)}</span>`).join('')}</div></div>` : ''}
      ${mine ? '<div id="cmViz" class="cm-viz"></div>' : ''}
      ${res.metrics.length ? `<div class="panel auto"><div class="panel-t"><span>На общей шкале</span><span class="mut">у каждого показателя своя, общая для всех записей; длина — величина без знака</span></div><div class="cm-g">${res.metrics.map(bars).join('')}</div></div>` : '<div class="mut">Общих показателей у этих записей нет.</div>'}`;
    if (mine) VZ.compare($('#cmViz'), R.map((r) => r.session), (s) => U.when(R.find((r) => r.session === s).started)).then((f) => (extra = f));
    U.charts(() => { if (extra && $('#cmViz')) extra(); const cv = $('#cmCv'); if (!cv || !res || !res.curves) return; const L = res.curves.log;
      const s = res.curves.series.map((q, i) => { const k = q.x.map((x, j) => j).filter((j) => !L || (q.x[j] >= 2 && q.x[j] <= 40)); return { x: k.map((j) => q.x[j]), y: k.map((j) => (L ? Math.log10((q.y[j] || 0) + 1e-9) : q.y[j])), color: E.chColor(i), width: 2, dash: i > 5 ? [6, 4] : null }; });
      CH.lines(cv, s, { ...(L ? { xmin: 0, xmax: 40 } : {}), xticks: 8, xfmt: (x) => U.nf(x, 1), yfmt: (y) => U.nf(L ? 10 ** y : y) }); });
  }
})();
