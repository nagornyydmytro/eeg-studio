// Точка входа клиента.
(function () {
  const E = EEG, Q = new URLSearchParams(location.search);
  $$('.nav').forEach((b) => (b.onclick = () => E.show(b.dataset.view)));
  E.api('/api/language').then((l) => {  // кнопка показывает язык, на который переключит; полный выбор — в настройках
    const i = l.languages.findIndex((x) => x.id === l.language), to = l.languages[(i + 1) % l.languages.length], b = $('#langBtn');
    b.textContent = to.id.toUpperCase(); b.title = to.name; b.setAttribute('aria-label', to.name); b.lang = to.id;
    b.onclick = E.guard(async () => { await E.api('/api/language', { language: to.id }); location.reload(); });
  }).catch(() => {});
  $('#themeBtn').onclick = () => E.setTheme(document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark');
  const qTheme = Q.get('theme');
  E.setTheme(qTheme === 'light' || qTheme === 'dark' ? qTheme : (localStorage.getItem('eeg-theme') || 'dark'));
  if (Q.has('still')) document.documentElement.classList.add('still');
  E.on('train', (m) => { if (E.state) E.state.train_running = m.running; });
  E.show(Q.get('view') || 'home', { boot: true });  // экран виден сразу, данные он берёт после первого состояния сервера
  let booted = false;
  E.on('state', () => { if (!booted) { booted = true; E.emit('view', E.view); } });
  E.connect();
  const note = sessionStorage.getItem('eeg-note'); if (note) { sessionStorage.removeItem('eeg-note'); E.toast(note); }

  // вернуться на экран идущего опыта, например после обновления страницы
  E.resumeRun = E.guard(async () => {
    const e = E.state && E.state.experiment; if (!e || e.finished || e.aborted || E.run) return;
    const p = await E.findProtocol(e.protocol); if (p) E.openRun(p);
  });
  if (Q.has('run')) E.on('hello', E.resumeRun);
  E.initExperiments && E.initExperiments();

  // ---------- окна и клавиатура ----------
  const FOCUS = 'button:not([disabled]), input:not([disabled]), select:not([disabled]), textarea:not([disabled]), summary, a[href]';
  const vis = (el) => el.offsetParent !== null || el.closest('.switch');
  const modals = ['#confirmModal', '#expModal'].map((s) => $(s));  // верхнее окно первым
  const top = () => modals.find((m) => !m.classList.contains('hidden'));
  modals.forEach((m) => {
    let from = null, open = false;
    new MutationObserver(() => {
      const now = !m.classList.contains('hidden'); if (now === open) return; open = now;
      if (now) { from = document.activeElement; if (!m.contains(from)) { const f = $$(FOCUS, m).find(vis); if (f) f.focus({ preventScroll: true }); } }
      else if (from && from.isConnected && !E.run && !top()) from.focus({ preventScroll: true });
    }).observe(m, { attributes: true, attributeFilter: ['class'] });
  });
  document.addEventListener('click', (e) => $$('details.mnu[open]').forEach((d) => { if (!d.contains(e.target) || e.target.closest('.mnu-b button')) d.open = false; }));
  document.addEventListener('keydown', (e) => {
    const m = top();
    if (e.key === 'Tab' && m) {  // фокус не уходит под открытое окно
      const f = $$(FOCUS, m).filter(vis); if (!f.length) return;
      const i = f.indexOf(document.activeElement);
      if (i < 0 || (e.shiftKey ? i === 0 : i === f.length - 1)) { e.preventDefault(); f[e.shiftKey ? f.length - 1 : 0].focus(); }
    }
    if (e.key === 'Escape' && m === modals[0]) { const no = $('#cNo'); no ? no.click() : m.classList.add('hidden'); e.stopImmediatePropagation(); }  // Esc закрывает только верхнее окно
  }, true);
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { $$('details.mnu[open]').forEach((d) => (d.open = false)); $('#expModal').classList.add('hidden'); $('#drawer').classList.add('hidden'); $$('.pop').forEach((p) => p.remove()); return; }
    if (E.run || top()) return;
    const rail = $$('.rail .nav');
    if (e.altKey && !e.ctrlKey && !e.shiftKey && /^Digit[1-8]$/.test(e.code)) { e.preventDefault(); rail[+e.code[5] - 1].click(); return; }
    const group = document.activeElement && document.activeElement.classList.contains('nav') && document.activeElement.parentElement; if (!group) return;
    const d = { ArrowDown: 1, ArrowRight: 1, ArrowUp: -1, ArrowLeft: -1 }[e.key]; if (!d) return;
    e.preventDefault(); const list = $$(':scope > .nav', group).filter((b) => !b.classList.contains('hidden')); list[(list.indexOf(document.activeElement) + d + list.length) % list.length].focus();
  });
  $$('.rail .nav').forEach((b, i) => (b.title = `${b.textContent.trim()} (Alt+${i + 1})`));
})();
