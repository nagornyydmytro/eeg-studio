// Экран «Управление»: распознанная команда, привязки к действиям Windows, тестовый режим, аварийная остановка.
(function () {
  const E = EEG;
  let actions = [], models = [], ctl = null, labels = {};

  async function load() {
    actions = (await E.api('/api/control/actions')).actions;
    const r = await E.api('/api/models'); models = r.models;
    if (!E.protocols) E.protocols = await E.api('/api/experiments');
    labels = {}; E.protocols.protocols.forEach((p) => p.classes.forEach((c) => (labels[c.id] = c.label))); labels.none = 'Нет команды'; labels.rest = 'Нет команды';
    $('#ctlModel').innerHTML = '<option value="">Не выбрана</option>' + models.map((m) => `<option value="${m.id}" ${r.active === m.id ? 'selected' : ''}>${E.esc(m.algorithm_name)} · ${(m.balanced_accuracy * 100).toFixed(0)}% · ${E.esc(m.label)}</option>`).join('');
    await E.refresh(); ctl = E.state.control; render();
  }
  $('#ctlModel').onchange = E.guard(async (e) => { await E.api('/api/model/load', { id: e.target.value || null }); await load(); });

  function actionSelect(cls, b) {
    const groups = [...new Set(actions.map((a) => a.group))];
    return `<select data-act="${cls}"><option value="">— нет действия —</option>${groups.map((g) => `<optgroup label="${g}">${actions.filter((a) => a.group === g).map((a) => `<option value="${a.id}" ${b && b.action === a.id ? 'selected' : ''}>${a.label}</option>`).join('')}</optgroup>`).join('')}</select>`;
  }
  function render() {
    const m = E.state.model; const box = $('#ctlBindings');
    $('#ctlTop').classList.toggle('hidden', !m);
    if (!m) $('#ctlBars').innerHTML = E.empty('chip', 'Ожидание модели', 'Здесь будет видно, что распознаётся прямо сейчас: крупно главный класс, ниже вероятности остальных.');
    if (!m) { box.innerHTML = E.empty('cursor', 'Модель не выбрана', 'Выберите обученную модель вверху: команды привяжутся к её классам.', null, ['К обучению', 'training']); }
    else {
      const classes = m.classes.filter((c) => c !== 'none');
      const byClass = Object.fromEntries(ctl.bindings.map((b) => [b.class_id, b]));
      box.innerHTML = classes.map((c) => { const b = byClass[c]; return `<div class="bind" data-c="${E.esc(c)}"><div class="cn">${E.esc(labels[c] || c)}</div>${actionSelect(c, b)}<button class="icon-btn" data-open="${E.esc(c)}" title="Параметры">${icon('gear')}</button>
        <div class="ex">${b ? extra(b) : '<span class="mut">Выберите действие</span>'}</div></div>`; }).join('');
      $$('[data-act]', box).forEach((s) => (s.onchange = E.guard(async () => { if (!s.value) { await E.api('/api/control/binding/' + s.dataset.act, undefined, 'DELETE'); } else { await E.api('/api/control/binding', { class_id: s.dataset.act, action: s.value, threshold: .7, debounce: 3, cooldown_s: 1.5, params: {} }); } await load(); })));
      $$('[data-open]', box).forEach((b) => (b.onclick = () => b.closest('.bind').classList.toggle('open')));
      $$('.ex [data-p]', box).forEach((i) => (i.onchange = E.guard(save)));
    }
    $('#testMode').checked = ctl.test_mode; $('#realMode').checked = ctl.real_enabled;
    const src = E.state.source || {}, synth = m && m.label === 'СИНТЕТИКА';
    const why = src.simulated ? 'Недоступно: источник — симулятор. Симулятор никогда не выполняет реальные действия.'
      : src.kind !== 'npg' ? 'Недоступно: replay и импорт работают только в тестовом режиме. Нужна физическая плата.'
      : !src.hardware_verified ? 'Недоступно: совместимость с платой не подтверждена.'
      : !m ? 'Выберите модель.' : synth ? 'Недоступно: модель обучена на синтетике.'
      : (m.source_kind !== 'device' || !m.validated) ? 'Недоступно: модель не проверена на личных записях с платы.'
      : !E.state.kill_active ? 'Недоступно: аварийная клавиша не зарегистрирована.' : '';
    $('#realMode').disabled = !!why;
    $('#realHint').textContent = why || `Аварийная остановка: ${ctl.kill_hotkey}`;
    $('#killHint').textContent = `Аварийная клавиша: ${ctl.kill_hotkey}`;
    const bd = $('#ctlBadge'); bd.textContent = ctl.real_enabled ? 'РЕАЛЬНОЕ УПРАВЛЕНИЕ' : ctl.test_mode ? 'тестовый режим' : 'выключено'; bd.className = 'chip' + (ctl.real_enabled ? ' warn' : '');
    renderLog();
  }
  function extra(b) {
    const a = actions.find((x) => x.id === b.action); let s = '';
    if ('step' in a.params) s += `<label>Шаг, px <input class="num" data-p="step" type="number" value="${b.params.step}"></label>`;
    if ('amount' in a.params) s += `<label>Прокрутка <input class="num" data-p="amount" type="number" value="${b.params.amount}"></label>`;
    if (b.action === 'key') s += `<label>Клавиша <input class="num" data-p="key" style="width:5rem" value="${E.esc(b.params.key)}"></label>${['ctrl', 'alt', 'shift', 'win'].map((m) => `<label><input type="checkbox" data-p="mod" value="${m}" ${b.params.modifiers.includes(m) ? 'checked' : ''}> ${m}</label>`).join('')}`;
    s += `<label>Порог <input type="range" data-p="threshold" min="0.4" max="0.95" step="0.05" value="${b.threshold}"> <b>${Math.round(b.threshold * 100)}%</b></label><label>Подряд <input class="num" data-p="debounce" type="number" min="1" max="20" value="${b.debounce}"></label><label>Пауза, с <input class="num" data-p="cooldown" type="number" min="0.2" step="0.5" value="${b.cooldown_s}"></label>`;
    return s;
  }
  async function save(ev) {
    const row = ev.target.closest('.bind'), c = row.dataset.c, sel = row.querySelector('[data-act]').value;
    const g = (n) => row.querySelector(`[data-p="${n}"]`); const params = {};
    if (g('step')) params.step = +g('step').value; if (g('amount')) params.amount = +g('amount').value;
    if (g('key')) { params.key = g('key').value; params.modifiers = [...row.querySelectorAll('[data-p="mod"]:checked')].map((x) => x.value); }
    await E.api('/api/control/binding', { class_id: c, action: sel, params, threshold: +g('threshold').value, debounce: +g('debounce').value, cooldown_s: +g('cooldown').value });
    await load();
  }
  $('#testMode').onchange = E.guard(async (e) => { const r = await E.api('/api/control/mode', { test_mode: e.target.checked }); ctl = r; E.state.control = r; render(); });
  $('#realMode').onchange = E.guard(async (e) => {
    if (!e.target.checked) { ctl = await E.api('/api/control/mode', { real_enabled: false }); E.state.control = ctl; return render(); }
    e.target.checked = false;
    const c = $('#confirmCard'); $('#confirmModal').classList.remove('hidden');
    c.innerHTML = `<h3 style="margin:0 0 .6rem">Включить реальное управление?</h3><p class="mut" style="line-height:1.5">Распознанные команды будут выполнять действия на этом компьютере: движение мыши, клики, клавиши. Модель может ошибаться. Аварийная остановка: <b>${ctl.kill_hotkey}</b> или кнопка «Стоп». Введите слово ВКЛЮЧИТЬ.</p><input id="cWord" class="num" style="width:100%;margin:.6rem 0" placeholder="ВКЛЮЧИТЬ"><div class="mc-actions"><button class="btn ghost" id="cNo">Отмена</button><button class="btn danger" id="cYes">Включить</button></div>`;
    $('#cNo').onclick = () => $('#confirmModal').classList.add('hidden');
    $('#cYes').onclick = E.guard(async () => { ctl = await E.api('/api/control/mode', { real_enabled: true, confirm: ((w) => (w === E.tr('ВКЛЮЧИТЬ') ? 'ВКЛЮЧИТЬ' : w))($('#cWord').value.trim()) }); E.state.control = ctl; $('#confirmModal').classList.add('hidden'); render(); });
  });
  $('#killBtn').onclick = E.guard(async () => { ctl = await E.api('/api/control/kill', {}); E.state.control = ctl; render(); E.toast('Реальное управление выключено'); });

  function renderLog() {
    const rows = (ctl.log || []).slice().reverse().map((l) => {
      const t = new Date(l.t * 1000).toLocaleTimeString('ru-RU');
      return l.event === 'kill' ? `<div class="k">${t} · СТОП · ${E.esc(l.reason)}</div>` : `<div>${t} · ${E.esc(labels[l.class_id] || l.class_id)} → ${E.esc((actions.find((a) => a.id === l.action) || {}).label || l.action)} · ${(l.confidence * 100).toFixed(0)}% · ${E.esc(l.reason)}</div>`;
    });
    $('#ctlLog').innerHTML = rows.join('') || '<div class="mut">Пока нет событий</div>';
  }
  E.on('prediction', (m) => {
    ctl = m.control; if (E.state) E.state.control = ctl;
    if (E.view !== 'control') return;
    const top = m.top, conf = m.proba[top];
    const el = $('#ctlTop'); el.textContent = labels[top] || top; el.className = 'ctl-top' + (top === 'none' ? ' none' : '');
    $('#ctlMs').textContent = `расчёт ${m.ms} мс`;
    const order = Object.entries(m.proba).sort((a, b) => b[1] - a[1]);
    $('#ctlBars').innerHTML = order.map(([c, p]) => `<div class="pbar"><span>${E.esc(labels[c] || c)}</span><div class="track"><i style="width:${(p * 100).toFixed(0)}%;${c === top ? '' : 'opacity:.45'}"></i></div><span>${(p * 100).toFixed(0)}%</span></div>`).join('');
    if (m.decisions.length) renderLog();
    const bd = $('#ctlBadge'); bd.textContent = ctl.real_enabled ? 'РЕАЛЬНОЕ УПРАВЛЕНИЕ' : ctl.test_mode ? 'тестовый режим' : 'выключено';
    if (!ctl.real_enabled) { $('#realMode').checked = false; }
  });
  // без сигнала и при несовместимой модели прошлый результат не остаётся на экране
  function stale() {
    const s = E.state; if (!s || !s.model || E.view !== 'control') return;
    const why = !s.live ? 'Нет сигнала' : s.model_mismatch ? 'Модель не подходит: ' + s.model_mismatch : '';
    if (!why) return;
    $('#ctlTop').textContent = why; $('#ctlTop').className = 'ctl-top none'; $('#ctlBars').innerHTML = ''; $('#ctlMs').textContent = '';
  }
  E.on('stream', stale); E.on('state', stale);
  E.on('view', (v) => { if (v === 'control') E.guard(load)(); });
})();
