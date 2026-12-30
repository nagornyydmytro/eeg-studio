// «Научная база»: темы, открытые наборы, источники. Здесь же место отчёта в открытой выборке: решает сервер (research/sample.py), тут рисунок.
(function () {
  const E = EEG, esc = E.esc;
  const TABS = [['topics', 'Темы'], ['data', 'Открытые данные'], ['refs', 'Источники']];
  const LV = { yes: ['ok', 'доступно на плате'], partly: ['warn', 'доступно частично'], no: ['dim', 'недоступно'] }, CMP = { yes: ['ok', 'сопоставимо'], partly: ['warn', 'частично'], no: ['dim', 'не сопоставимо'] };
  const KIND = { 'meta-analysis': 'метаанализ', review: 'обзор', guideline: 'рекомендации', study: 'исследование', dataset: 'набор данных' };
  let tab = 'topics', topic = null, set = null, q = '', D = null;
  const L = (t) => (t == null ? null : typeof t === 'string' ? t : t[E.lang || 'ru'] || t.ru);  // тексты базы хранятся сразу на двух языках
  const nf = (v, d = 2) => (+v).toLocaleString('ru-RU', { maximumFractionDigits: d });
  // готовый текст общий переводчик не трогает: иначе он меняет запятую в «12,722» на точку
  const tx = (t) => (t && typeof t === 'object' ? `<span translate="no">${esc(L(t))}</span>` : esc(t));
  const NO = 'не указано', own = (t) => (t == null ? NO : tx(t));
  const link = (r) => `<a href="${esc(r.url)}" target="_blank" rel="noopener noreferrer">${esc(r.doi || r.url)}</a>`;
  const src = (k) => { const r = D.refs[k]; return `<div class="ev-ref"><span translate="no">${esc(r.authors)} (${r.year}). ${esc(r.title)}. <i>${esc(r.journal || '')}</i></span> <span class="tag">${KIND[r.kind] || r.kind}</span><br>${link(r)}</div>`; };
  const panel = (t, body, cls = 'flags') => `<div class="panel auto"><div class="panel-t"><span>${t}</span></div><div class="${cls}">${body}</div></div>`;
  const tag = ([c, t]) => `<span class="tag ${c}">${t}</span>`;

  async function load() {
    if (!D) { const [t, d, r] = await Promise.all(['topics', 'datasets', 'refs'].map((x) => E.api('/api/research/' + x))); D = { topics: t.topics, sets: d.datasets, refs: r.refs }; }
    draw();
  }
  function draw() {
    $('#evTabs').innerHTML = TABS.map(([k, t]) => `<button class="tab ${k === tab ? 'on' : ''}" data-t="${k}">${t}</button>`).join('');
    $$('#evTabs .tab').forEach((b) => (b.onclick = () => { tab = b.dataset.t; draw(); }));
    if (tab === 'refs') return refs();
    const list = tab === 'topics' ? D.topics : D.sets, id = tab === 'topics' ? topic : set, cur = list.find((x) => x.id === id) || list[0], at = $('#evBody .st-list');
    const top = at ? at.scrollTop : 0;
    $('#evBody').innerHTML = `<div class="st-grid"><div class="st-list">${list.map((x) => `<button class="st-item ${x === cur ? 'on' : ''}" data-k="${x.id}"><span class="t">${tx(x.title || x.name)}${tag(x.feasibility ? LV[x.feasibility.level] : CMP[x.comparability.level])}</span>
      <span class="s">${x.measures ? x.measures.map((m) => tx(m.name)).join(' · ') : `${x.source}${x.n ? ` · ${x.n} чел.` : ''}`}</span></button>`).join('')}</div><div class="st-detail" id="evView">${tab === 'topics' ? topicHtml(cur) : setHtml(cur)}</div></div>`;
    $('#evBody .st-list').scrollTop = top;
    $$('#evBody [data-k]').forEach((b) => (b.onclick = () => { if (tab === 'topics') topic = b.dataset.k; else set = b.dataset.k; draw(); const n = $(`#evBody [data-k="${b.dataset.k}"]`); if (n) n.focus(); }));
  }
  const nums = (t, keys) => keys.map((k) => t.refs.indexOf(k) + 1).join(', ');
  const claims = (t, a) => a.map((x) => `<div>${tx(x)} <span class="mut">[${nums(t, x.refs)}]</span></div>`).join('');
  const topicHtml = (t) => `<div class="rep-head"><div><h2>${tx(t.title)}</h2><p>${tx(t.feasibility.why)}</p></div></div>
    <div class="res-grid">${panel('Что нашли', claims(t, t.findings))}${panel('Что не повторилось или спорно', claims(t, t.replication))}</div>
    ${panel('Как измеряют', `<div>${tx(t.methods)}</div><div>${t.measures.map((m) => tx(m.name)).join(' · ')}</div><div>Электроды: <span translate="no">${t.electrodes.join(', ')}</span></div><div>Частота записи: от ${t.min_fs} Гц</div><div class="mut">${tx(t.equipment)}</div>`)}
    ${panel('Источники', t.refs.map((k, i) => `<div class="ev-n"><span class="mut">${i + 1}</span>${src(k)}</div>`).join(''))}`;
  function setHtml(d) {
    const age = d.age ? `${nf(d.age[0], 0)}–${nf(d.age[1], 0)}` : NO, size = d.size_mb ? (d.size_mb >= 1000 ? `${nf(d.size_mb / 1000, 1)} ГБ` : `${d.size_mb} МБ`) : NO;
    const row = [['Люди', own(d.population)], ['Число участников', d.n ?? NO], ['Возраст, лет', age], ['Прибор', own(d.device)], ['Электродов', d.electrodes ?? NO], ['Референт', own(d.reference)], ['Частота, Гц', d.fs ?? NO], ['Протокол', own(d.protocol)], ['Лицензия', own(d.license)], ['Объём', size]];
    return `<div class="rep-head"><div><h2 translate="no">${esc(d.name)}</h2><p>${tx(d.comparability.why)}</p></div></div>
      <div class="panel auto"><table class="tb ev-tb"><tbody>${row.map(([k, v]) => `<tr><td>${k}</td><td>${v}</td></tr>`).join('')}</tbody></table></div>
      ${panel('Ограничения сравнения', `<div>${tx(d.limits)}</div>`)}${panel('Источник', `<div><a href="${esc(d.url)}" target="_blank" rel="noopener noreferrer">${esc(d.url)}</a></div>${src(d.ref)}`)}`;
  }
  function refs() {
    const list = () => { const s = q.trim().toLowerCase(), r = Object.entries(D.refs).filter(([, x]) => !s || `${x.authors} ${x.year} ${x.title} ${x.journal} ${x.doi}`.toLowerCase().includes(s)).sort((a, b) => b[1].year - a[1].year);
      $('#evRefs').innerHTML = r.map(([k]) => src(k)).join('') || '<div>Ничего не найдено</div>'; };
    $('#evBody').innerHTML = `<label class="sel ev-q st-form"><span>Поиск</span><input id="evQ" type="text" value="${esc(q)}"></label><div class="panel auto"><div class="flags" id="evRefs"></div></div>`;
    $('#evQ').oninput = (e) => { q = e.target.value; list(); }; list();
  }
  E.on('view', (v) => { if (v === 'evidence') E.guard(load)(); });

  // ---------- место отчёта в открытой выборке ----------
  const strip = (r) => { const m = Math.max(...r.hist), w = 100 / r.hist.length;
    return `<svg class="ev-strip" viewBox="0 0 100 30" preserveAspectRatio="none" aria-hidden="true">${r.hist.map((n, i) => `<rect x="${i * w + .3}" y="${30 - 28 * n / m}" width="${w - .6}" height="${28 * n / m}" fill="var(--tx3)" opacity=".55"/>`).join('')}<line x1="${100 * r.at}" x2="${100 * r.at}" y1="0" y2="30" stroke="var(--c0)" stroke-width="2" vector-effect="non-scaling-stroke"/></svg>`; };
  E.openSample = async (r, box) => {
    if (!box || !['alpha', 'iaf'].includes(r.method) || r.simulated) return;
    let s; try { s = await E.api('/api/research/sample/' + r.session); } catch (e) { return; }  // отчёт полон и без этого блока
    if (!box.isConnected) return;
    if (s.refused) { box.innerHTML = `<div class="mut">Сравнения с открытой выборкой нет. ${esc(s.refused)}.</div>`; return; }
    box.innerHTML = `<div class="panel auto"><div class="panel-t"><span>Среди участников открытой выборки</span><span class="mut">${esc(s.channels.join(', '))}</span></div>
      <div class="ev-rows">${s.rows.map((x) => `<div class="ev-row"><span>${r.info[x.id].label}<small>${nf(x.value)} ${r.info[x.id].unit}; у половины выборки от ${nf(x.p25)} до ${nf(x.p75)}</small></span>${strip(x)}<b>выше, чем у ${x.percentile} % из ${x.n}</b></div>`).join('')}</div>
      <div class="flags"><div class="mut">Исследовательская выборка, не клиническая норма: возраст не указан, другой усилитель, по одной минуте на условие. <a href="${esc(s.sample.url)}" target="_blank" rel="noopener noreferrer">${esc(s.sample.title)}</a>, ${esc(s.sample.license)}.</div></div></div>`;
  };
})();
