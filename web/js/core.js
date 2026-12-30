// Ядро клиента: API, WebSocket, состояние, тема, утилиты.
window.EEG = {
  token: document.querySelector('meta[name=eeg-token]').content,
  state: null, fs: 500, nch: 6, positions: [], enabled: [true, true, true, true, true, true],
  buf: null, total: 0, writePos: 0, events: [], listeners: {}, selCh: 0, spec: [], specFreqs: [], bands: null, quality: [], psd: null,
};
const E = EEG;
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
window.$ = $; window.$$ = $$;

E.on = (t, f) => ((E.listeners[t] ||= []).push(f));
E.emit = (t, d) => (E.listeners[t] || []).forEach((f) => { try { f(d); } catch (e) { console.error(t, e); } });

E.api = async (path, body, method) => {
  const opt = { method: method || (body === undefined ? 'GET' : 'POST'), headers: { 'X-EEG-Token': E.token } };
  if (body !== undefined) { opt.headers['Content-Type'] = 'application/json'; opt.body = JSON.stringify(body); }
  let r;
  try { r = await fetch(path, opt); } catch (e) { E.netFail = true; const err = new Error('Нет связи со студией. Подключаюсь снова…'); err.network = true; throw err; }
  if (r.status === 403 && (await r.clone().text()).startsWith('403: no token')) { E.checkRestart(); const err = new Error('Студия перезапустилась. Обновляю страницу…'); err.status = 403; err.network = true; throw err; }
  if (!r.ok) {
    let msg = r.statusText, need = null, src = null;
    try { const j = await r.json(); msg = j.detail || msg; src = j.source; need = j.protocol; } catch (e) { /* не JSON */ }
    if (r.status === 428 && E.onPrepRequired) E.onPrepRequired(path, body, need);
    const err = new Error(msg); err.status = r.status; err.source = src || msg; throw err;  // source — исходная строка: по ней узнаётся причина
  }
  const ct = r.headers.get('content-type') || '';
  return ct.includes('json') ? r.json() : r;
};

E.toast = (msg, err) => {
  const t = $('#toast');
  t.textContent = msg; t.className = 'toast' + (err ? ' err' : '');
  clearTimeout(E._tt); E._tt = setTimeout(() => t.classList.add('hidden'), err ? 6000 : 3200);
};
E.guard = (fn) => async (...a) => { try { return await fn(...a); } catch (e) { E.toast(e.message || String(e), true); } };

// ---------- язык ----------
// Переводит web/js/i18n.js на выводе; здесь только то, что переводить нельзя (имена, названия пользователя), и вид чисел в таблицах.
E.lang = (window.EEG_I18N && window.EEG_I18N.lang) || 'ru';
const BUILT_IN = ['По умолчанию', 'Демонстрация'];  // имена, которые дала сама студия: переводятся
E.own = (...names) => { if (E.lang !== 'ru') window.EEG_I18N.protect(...names.filter((n) => n && !BUILT_IN.includes(n))); };
E.tr = (s) => (E.lang === 'ru' ? s : window.EEG_I18N.tr(s));
E.who = (name) => (BUILT_IN.includes(name) || ((E.state || {}).profiles || []).some((p) => p.demo && p.name === name) ? E.esc(name) : `<span translate="no">${E.esc(name)}</span>`);
E.csv = (rows) => {  // русская таблица: «;» и десятичная запятая; остальные языки: запятая и точка
  const ru = E.lang === 'ru', cell = (c) => (typeof c === 'number' ? (ru ? String(+c.toPrecision(6)).replace('.', ',') : String(+c.toPrecision(6))) : `"${E.tr(String(c ?? '')).replace(/^[=+@\t\r-]/, "'$&").replace(/"/g, '""')}"`);
  return new Blob(['\ufeff' + rows.map((r) => r.map(cell).join(ru ? ';' : ',')).join('\r\n')], { type: 'text/csv' });
};
E.languagePick = (box) => E.api('/api/language').then((l) => {
  box.innerHTML = l.languages.map((x) => `<button data-v="${x.id}" lang="${x.id}" translate="no" class="${x.id === l.language ? 'on' : ''}">${E.esc(x.name)}</button>`).join('');
  $$('button', box).forEach((b) => (b.onclick = E.guard(async () => { if (b.dataset.v === E.lang) return; await E.api('/api/language', { language: b.dataset.v }); location.reload(); })));
}).catch(() => { box.innerHTML = ''; });
const loadOwn = () => { if (E.lang !== 'ru') E.api('/api/language').then((l) => E.own(...l.own)).catch(() => {}); };
['hello', 'profile', 'corpora'].forEach((t) => E.on(t, loadOwn)); E.on('view', (v) => { if (v === 'studies' || v === 'typing') loadOwn(); });
E.on('language', (m) => { if (m.language !== E.lang) location.reload(); });

E.css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
E.chColor = (i) => E.css('--c' + (i % 6));
E.bandColor = (b) => E.css('--b-' + b);
E.fmtTime = (s) => { s = Math.max(0, Math.round(s)); const m = Math.floor(s / 60), r = s % 60; return `${m}:${String(r).padStart(2, '0')}`; };
E.fmtDur = (s) => (s >= 3600 ? `${Math.floor(s / 3600)} ч ${Math.round((s % 3600) / 60)} мин` : s >= 60 ? `${Math.round(s / 60)} мин` : `${Math.round(s)} с`);
E.esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
E.plural = (n, one, few, many) => { const a = Math.abs(n) % 100, b = a % 10; return `${n} ${a > 10 && a < 20 ? many : b === 1 ? one : b > 1 && b < 5 ? few : many}`; };
E.fmtSize = (b) => { const mb = b / 1048576, f = (v) => v.toLocaleString('ru-RU', { maximumFractionDigits: 1 }); return mb >= .1 ? f(mb) + ' МБ' : f(b / 1024) + ' КБ'; };
E.fmtDate = (t) => new Date(t * 1000).toLocaleString('ru-RU', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' });
E.kindLabel = (k) => ({ simulator: 'синтетика', device: 'устройство', dataset: 'импорт' }[k] || k);

// ---------- тема ----------
E.setTheme = (t) => {
  document.documentElement.dataset.theme = t;
  localStorage.setItem('eeg-theme', t);
  $('#themeBtn').innerHTML = icon(t === 'dark' ? 'sun' : 'moon');
  E.emit('theme');
};

// ---------- кольцевой буфер сигнала ----------
E.allocBuf = (nch, fs) => {
  E.nch = nch; E.fs = fs;
  E.bufLen = Math.ceil(fs * 120);  // две минуты назад для прокрутки
  E.buf = Array.from({ length: nch }, () => new Float32Array(E.bufLen));
  E.total = 0; E.renderPos = 0;
};
E.pushBlock = (first, n, nch, data) => {
  if (!E.buf || E.buf.length !== nch) E.allocBuf(nch, E.fs);
  if (first !== E.total) { E.total = first; E.renderPos = Math.max(0, first + n - E.fs * 0.1); }  // единая нумерация с сервером
  for (let i = 0; i < n; i++) {
    const idx = (E.total + i) % E.bufLen;
    for (let c = 0; c < nch; c++) E.buf[c][idx] = data[i * nch + c];
  }
  E.total += n;
};

// ---------- WebSocket ----------
// После перезапуска или обновления студии старый ключ страницы не принимается. Страница обновляется сама и остаётся на том же экране.
// Если в этот момент шла запись или опыт, человек сначала узнаёт, что произошло, и обновляет страницу кнопкой.
const busy = () => !!((E.state && E.state.recording) || (E.run && !(E.runSnap && (E.runSnap.finished || E.runSnap.aborted))));
E.checkRestart = async () => {
  if (E.restarted) return;
  let t;
  try { t = /name="?eeg-token"? content="([^"]+)"/.exec(await (await fetch('/', { cache: 'no-store' })).text()); } catch (e) { return; /* приложение ещё не запущено */ }
  if (!t || t[1] === E.token || E.restarted) return;
  E.restarted = true;
  if (!busy()) { sessionStorage.setItem('eeg-note', 'Студия обновилась, страница открыта заново'); location.reload(); return; }
  E.netBar('Студия перезапустилась во время записи, запись прервана. Всё, что успело сохраниться, лежит в разделе «Записи».', ['Обновить страницу', () => location.reload()]);
};
// фоновые опросы при обрыве связи не считаются ошибкой страницы: о связи говорит полоса вверху
window.addEventListener('unhandledrejection', (e) => { if (e.reason && e.reason.network) e.preventDefault(); });
E.netBar = (text, btn) => {
  const b = $('#netBar'); b.classList.toggle('hidden', !text); if (!text) { b.textContent = ''; return; }
  b.innerHTML = `<span>${E.esc(text)}</span>${btn ? `<button class="btn sm">${E.esc(btn[0])}</button>` : ''}`; if (btn) $('button', b).onclick = btn[1];
};
// короткий обрыв не показываем: связь обычно возвращается за секунду
let lostTimers = [];
const linkLost = () => {
  if (lostTimers.length || E.restarted) return;
  lostTimers = [setTimeout(() => !E.restarted && E.netBar('Нет связи со студией. Подключаюсь снова…'), 2500),
    setTimeout(() => !E.restarted && E.netBar('Студия не отвечает. Откройте её ярлыком «EEG Studio»: эта страница обновится сама.'), 12000)];
};
const linkBack = () => { lostTimers.forEach(clearTimeout); lostTimers = []; if (!E.restarted) E.netBar(''); if (E.netFail) { E.netFail = false; E.emit('view', E.view); } };  // экран, который не смог загрузиться, загружается снова
E.connect = () => {
  const ws = new WebSocket(`ws://${location.host}/ws?token=${encodeURIComponent(E.token)}`);
  ws.binaryType = 'arraybuffer';
  const dot = (ok) => { const d = $('#linkDot'); d.className = 'dot' + (ok ? '' : ' off'); d.title = ok ? 'Связь со студией есть' : 'Нет связи со студией'; d.setAttribute('aria-label', d.title); };
  ws.onclose = () => { dot(false); linkLost(); E.checkRestart(); if (!E.restarted) setTimeout(E.connect, 1500); };
  ws.onmessage = (m) => {
    if (typeof m.data !== 'string') {
      const h = new Uint32Array(m.data, 0, 4);
      const data = new Float32Array(m.data, 16);
      E.pushBlock(h[0], h[1], h[2], data);
      if (h[3]) E.lossAt = performance.now();
      return;
    }
    const msg = JSON.parse(m.data);
    if (msg.type === 'hello') { dot(true); E.applyState(msg.state); linkBack(); }
    E.emit(msg.type, msg);
  };
};

// Ответы приходят не по порядку: снимок, собранный до изменения списка участников (согласие, смена, имя), не затирает уже показанное.
let peopleRev = 0;
E.freshPeople = (r) => { if (r.people_rev == null) return true; if (r.people_rev < peopleRev) return false; peopleRev = r.people_rev; return true; };
E.applyState = (s) => {
  const prev = E.state;
  if (!E.freshPeople(s) && prev) s = { ...s, profiles: prev.profiles, profile: prev.profile };
  E.state = s; E.own(...(s.profiles || []).filter((p) => !p.demo).map((p) => p.name));  // имя участника демонстрации даёт программа, а не человек: оно переводится
  if (s.source && (!prev || !prev.source || prev.source.fs !== s.source.fs || prev.source.n_channels !== s.source.n_channels || !E.buf)) {
    E.allocBuf(s.source.n_channels, s.source.fs);
    E.enabled = Array.from({ length: s.source.n_channels }, (_, i) => E.enabled[i] ?? true);
  }
  E.positions = s.positions;
  E.emit('state', s);
};
E.on('stream', (m) => { if (E.state) Object.assign(E.state, { live: m.live, malformed: m.malformed, source_error: m.source_error, battery: m.battery }); });
// Ответ на запрос мог быть собран до появления сигнала, а прийти после сообщения о нём. Спектр приходит постоянно и исправляет устаревшее «нет сигнала».
E.on('spectrum', (m) => { if (E.state && m.live != null && E.state.live !== m.live) E.emit('stream', { ...E.state, live: m.live }); });
E.refresh = async () => { E.applyState(await E.api('/api/state')); };

E.PHN = { prep: 'Подготовка', show: 'Показ', delay: 'Пауза', imagine: 'Мысль', think: 'Мысль', inner: 'Про себя', type: 'Печать', typing: 'Печать', read: 'Чтение', speak: 'Речь', rest: 'Отдых', cue: 'Задание', recall: 'Вспомнить', confirm: 'Ответ', answer: 'Ответ', hide: 'Скрыто', track: 'Слежение', listen: 'Слушание', stim: 'Стимул' };

// ---------- пустые состояния ----------
// E.empty(иконка, заголовок, подсказка, [шаги], [текст кнопки, экран])
E.empty = (ic, title, hint, steps, btn) => `<div class="empty"><div class="em-ic">${window.icon(ic)}</div><b>${title}</b>${hint ? `<p>${hint}</p>` : ''}
  ${steps ? `<ol class="em-steps">${steps.map((s, i) => `<li><i>${i + 1}</i><span>${s}</span></li>`).join('')}</ol>` : ''}
  ${btn ? `<button class="btn sm" data-go="${btn[1]}">${btn[0]}</button>` : ''}</div>`;
document.addEventListener('click', (e) => { const b = e.target.closest('[data-go]'); if (b) E.show(b.dataset.go); });

// ---------- навигация ----------
// Восемь разделов в боковой панели; экраны внутри раздела переключаются в его заголовке. Разметка — index.html (data-sect, data-adv).
// Старые и описательные имена экранов продолжают работать: ссылки ?view=…, вызовы E.show(…), кнопки data-go.
E.ALIAS = { main: 'home', start: 'home', participants: 'people', profiles: 'people', profile: 'people', live: 'signal', catalog: 'experiments', research: 'studies', reports: 'results', history: 'results', recordings: 'records', sessions: 'records', models: 'training', model: 'training', board: 'hardware', device: 'hardware', setup: 'settings' };
E.resolve = (v) => { const k = E.ALIAS[v] || v; return document.getElementById('view-' + k) ? k : 'home'; };
E.adv = localStorage.getItem('eeg-adv') === 'on';  // расширенный режим
E.setAdv = (on) => { E.adv = !!on; localStorage.setItem('eeg-adv', on ? 'on' : 'off'); if (E.view) paintNav(E.view); E.emit('adv', E.adv); };

function paintNav(v) {
  const rail = $$('.rail .nav'), subs = $$('#sect .nav'), sect = ([...rail, ...subs].find((b) => b.dataset.view === v) || {}).dataset?.sect, on = (b, yes) => { b.classList.toggle('active', yes); yes ? b.setAttribute('aria-current', 'page') : b.removeAttribute('aria-current'); };
  rail.forEach((b) => on(b, b.dataset.sect === sect));
  let n = 0; const own = subs.find((b) => b.dataset.view === v), cur = (own && own.dataset.in) || v;  // data-in: экран открывается из другого и отдельной кнопки не имеет
  subs.forEach((b) => { const show = b.dataset.sect === sect && !b.dataset.in && (!('adv' in b.dataset) || E.adv || b.dataset.view === v); on(b, b.dataset.view === cur); b.classList.toggle('hidden', !show); n += show; });
  const box = $('#sect'), had = document.activeElement && box.contains(document.activeElement) ? document.activeElement : null, bar = $(`#view-${v} .bar-l`);
  box.classList.toggle('hidden', n < 2);
  bar.classList.toggle('has-sect', n > 1); if (box.parentElement !== bar) bar.prepend(box);
  if (had) had.focus();  // перенос в другой заголовок сбрасывает фокус клавиатуры
}
E.show = (name, opt = {}) => {
  const v = E.resolve(name), same = E.view === v;
  paintNav(v);
  $$('.view').forEach((s) => s.classList.toggle('active', s.id === 'view-' + v));
  $('#drawer').classList.add('hidden'); $$('.pop').forEach((p) => p.remove());
  E.view = v;
  if (!same && !opt.pop) {  // адрес хранит экран: обновление страницы и «Назад» возвращают на него
    const u = new URL(location.href); u.searchParams.set('view', v); if (!opt.boot) ['card', 'run'].forEach((k) => u.searchParams.delete(k));
    history[opt.boot ? 'replaceState' : 'pushState']({ view: v }, '', u);
  }
  if (!opt.boot) E.emit('view', v);
  requestAnimationFrame(() => window.dispatchEvent(new Event('resize')));
};
window.addEventListener('popstate', (e) => { if (e.state && e.state.view && !E.run) E.show(e.state.view, { pop: true }); });
