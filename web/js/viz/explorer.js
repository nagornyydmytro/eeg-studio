// «Исследователь»: одна запись, общая ось времени, общий курсор и выделенный участок, настраиваемые панели (panels.js).
// Класс рисует панели и ведёт данные; его же использует просмотр в разделе «Записи».
(function () {
  const V = VZ, E = EEG;
  const GUT = 78, RPAD = 62;  // поля панелей времени: слева имена, справа значения и масштаб
  const FILTERS = [['view', 'Обычный'], ['raw', 'Без фильтра'], ['slow', '0,3–10 Гц'], ['mid', '4–30 Гц'], ['alpha', '8–13 Гц'], ['emg', '20–200 Гц']];
  const BANDF = { raw: [null, null], slow: [.3, 10], mid: [4, 30], alpha: [8, 13], emg: [20, 200] };

  class Explorer {
    constructor(root, o = {}) {
      this.root = root; this.o = o; this.view = [0, 1]; this.sel = null; this.cur = null; this.gain = 1; this.common = false; this.filter = 'view'; this.band = 'alpha'; this.mode = 'pan'; this.headMode = 'power'; this.cond = null; this.model = null;
      this.off = new Set(); this.d = {}; this.err = {}; this.wait = new Set(); this.gen = 0; this.dirty = new Set();
      this.ro = new ResizeObserver(() => this.redraw()); this.ro.observe(root);
    }
    get alive() { return this.root.isConnected && this.root.offsetParent !== null; }

    // ---------- данные ----------
    async open(sid) {
      const gen = ++this.gen; this.sid = sid; this.info = null; this.d = {}; this.err = {}; this.wait.clear(); this.sel = null; this.cur = null; this.off.clear(); this.model = null; this.cond = null; this.models = []; clearTimeout(this._ft);
      $$('.vz-menu').forEach((m) => m.remove());  // меню относилось к прежней записи
      this.root.innerHTML = '<div class="empty">Открываю запись…</div>';
      let info; try { info = await V.get(sid + '/info'); if (info.kind === 'eeg' && info.conds.length > 1) this.models = (await V.get(sid + '/models')).models; } catch (e) { if (gen === this.gen) this.root.innerHTML = E.empty('x', 'Запись не открылась', E.esc(e.message)); return false; }
      if (gen !== this.gen) return false;
      if (info.duration < 1) { this.root.innerHTML = E.empty('clock', 'В записи нет данных', ''); return false; }
      this.info = info; this.ch = Math.min(E.selCh || 0, info.names.length - 1); this.view = [0, Math.min(info.duration, this.o.span || 30)]; this.model = (this.models.find((m) => !m.trained_here) || this.models[0] || {}).id;
      this.avail = Object.keys(V.PANELS).filter((k) => !V.PANELS[k].when || V.PANELS[k].when(this));
      this.key = 'eeg-viz-' + info.kind; let saved = null; if (!this.o.panels) try { saved = JSON.parse(localStorage.getItem(this.key)); } catch (e) { /* испорченная раскладка: берётся обычная */ }
      this.list = this.o.panels ? this.o.panels.filter((p) => this.avail.includes(p.id)) : V.layout(saved, this.avail, this.standard());
      this.build(); this.fetch(true); return true;
    }
    need(id, path) {  // данные, которые не зависят от окна времени: одна загрузка на запись
      if (this.d[id] || this.err[id]) return this.d[id];
      if (!this.wait.has(id)) { const gen = this.gen; this.wait.add(id); V.get(path || `${this.sid}/${id}`).then((r) => { if (gen === this.gen) this.d[id] = r; }, (e) => { if (gen === this.gen) this.err[id] = e.message; }).finally(() => { if (gen === this.gen) { this.wait.delete(id); this.redraw(); } }); }
      return null;
    }
    standard() { const d = V.DEFAULTS[this.info.kind] || V.DEFAULTS.eeg; return this.avail.includes('head3') ? d : d.map((p) => (p.id === 'head3' ? { id: 'head', size: 'm' } : p)); }  // без WebGL — плоская схема
    drop(id) { delete this.d[id]; delete this.err[id]; this.wait.delete(id); }
    filt() { return this.filter === 'view' ? this.info.view : BANDF[this.filter]; }
    has(...ids) { return this.list.some((p) => ids.includes(p.id)); }
    // Слои, зависящие от окна: крупный план всей записи загружается сразу, подробный — после остановки движения, с запасом по краям.
    fetch(now) { clearTimeout(this._ft); this._ft = setTimeout(() => this.load(), now ? 0 : 110); }
    load() {
      if (!this.info) return;
      const { duration: dur, fs } = this.info, [a, b] = this.view, w = b - a, px = Math.max(400, (this.tw || 1200)), A = Math.max(0, a - w * .5), B = Math.min(dur, b + w * .5);
      const [lo, hi] = this.filt(), fq = (lo ? '&lo=' + lo : '') + (hi ? '&hi=' + Math.min(hi, fs / 2 - 1) : '');
      const layer = (id, on, url, res, whole) => {
        if (!on) return;
        const L = (this[id] ||= {}); if (L.gen !== this.gen || L.url !== url(0, 0, 0)) this[id] = { gen: this.gen, url: url(0, 0, 0) };
        const S = this[id], go = (slot, x, y, n) => { const q = (S[slot + 'q'] = (S[slot + 'q'] || 0) + 1); S[slot + 'w'] = [x, y]; V.get(url(x, y, n)).then((r) => { if (this[id] === S && S[slot + 'q'] === q) { S[slot] = r; this.redraw(); } }, (e) => { if (this[id] === S && S[slot + 'q'] === q) { S.err = e.message; this.redraw(); } }); };
        if (!S.wholew) go('whole', 0, dur, whole);
        const have = S.finew, ok = have && have[0] <= a + 1e-6 && have[1] >= b - 1e-6 && have[1] - have[0] <= w * 3.2, coarse = dur / whole;
        if (!ok && coarse > res(w, px)) go('fine', A, B, Math.min(whole, Math.ceil((B - A) / res(w, px))));
      };
      const n3 = (v) => v.toFixed(3);
      layer('sig', true, (x, y, n) => `${this.sid}/trace?a=${n3(x)}&b=${n3(y)}&n=${n}${fq}`, (q, p) => Math.max(q / p, 1 / fs), 4000);
      layer('env', this.has('env'), (x, y, n) => `${this.sid}/trace?a=${n3(x)}&b=${n3(y)}&n=${n}&lo=20&hi=${Math.min(200, fs / 2 - 1)}&env=true`, (q, p) => Math.max(q / p, .02), 4000);
      layer('tf', this.has('spec', 'bands', 'asymt', 'head', 'head3'), (x, y, n) => `${this.sid}/tf?a=${n3(x)}&b=${n3(y)}&n=${n}&ch=${this.ch}`, (q) => Math.max(q / 450, .1), 900);
    }
    // лучший из загруженных слоёв для текущего окна
    pick(id) { const S = this[id]; if (!S || S.gen !== this.gen) return null; const f = S.finew, [a, b] = this.view; return S.fine && f[0] <= a + 1e-6 && f[1] >= b - 1e-6 && f[1] - f[0] < (this.info.duration) ? S.fine : S.whole || null; }

    // ---------- разметка ----------
    build() {
      const i = this.info, o = this.o, sel = (id, l, opts, cur) => `<label class="sel"><span>${l}</span><select data-x="${id}">${opts.map(([v, t]) => `<option value="${v}" ${v === cur ? 'selected' : ''}>${t}</option>`).join('')}</select></label>`;
      this.root.innerHTML = `<div class="vz-bar">
        <div class="ch-toggles" role="group" aria-label="Каналы">${i.names.map((n, c) => `<button class="ch-t" data-c="${c}" style="--cc:var(--c${c % 6})" aria-pressed="true"><i></i>${E.esc(n)}</button>`).join('')}</div>
        ${sel('filter', 'Фильтр показа', FILTERS.filter(([k]) => k !== 'emg' || i.fs > 420).map(([k, t]) => [k, k === 'view' ? `${V.nf(i.view[0])}–${V.nf(i.view[1])} Гц` : t]), this.filter)}
        ${sel('common', 'Масштаб', [['', 'У каждого канала свой'], ['1', 'Общий']], this.common ? '1' : '')}
        <div class="seg" role="group" aria-label="Амплитуда"><button data-g="1.4" title="Крупнее (стрелка вверх)">Крупнее</button><button data-g="0.714" title="Мельче (стрелка вниз)">Мельче</button></div>
        <div class="seg" role="group" aria-label="Мышь"><button data-m="pan" class="on" title="Тянуть — листать">Листать</button><button data-m="sel" title="Тянуть — выделить участок. То же с клавишей Shift">Выделять</button></div>
        <button class="btn ghost sm" data-x="all" title="Двойной щелчок по графику">Вся запись</button>
        <span class="vz-fill"></span>
        ${o.panels ? '' : `<button class="btn ghost sm" data-x="menu" aria-haspopup="true">${icon('gear')}<span>Панели</span></button>`}
        <button class="btn ghost sm" data-x="png">${icon('download')}<span>PNG</span></button></div>
        <div class="vz-grid"><div class="vz-time"></div><div class="vz-side"></div></div>`;
      const q = (s) => $(s, this.root);
      $$('[data-c]', this.root).forEach((b) => (b.onclick = (e) => { const c = +b.dataset.c; if (e.shiftKey) return this.setCh(c); this.off.has(c) ? this.off.delete(c) : this.off.size < i.names.length - 1 && this.off.add(c); b.classList.toggle('off', this.off.has(c)); b.setAttribute('aria-pressed', !this.off.has(c)); this.redraw(); }));
      q('[data-x=filter]').onchange = (e) => { this.filter = e.target.value; this.fetch(true); };
      q('[data-x=common]').onchange = (e) => { this.common = !!e.target.value; this.redraw(); };
      $$('[data-g]', this.root).forEach((b) => (b.onclick = () => this.setGain(+b.dataset.g)));
      $$('[data-m]', this.root).forEach((b) => (b.onclick = () => { this.mode = b.dataset.m; $$('[data-m]', this.root).forEach((x) => { x.classList.toggle('on', x === b); x.setAttribute('aria-pressed', x === b); }); }));
      q('[data-x=all]').onclick = () => this.setView(0, i.duration);
      q('[data-x=png]').onclick = E.guard(() => this.png());
      const menu = q('[data-x=menu]'); if (menu) menu.onclick = () => this.menu(menu);
      this.panels();
    }
    panels() {
      Object.values(this.P || {}).forEach((q) => q.h3 && q.h3.close());
      const tm = $('.vz-time', this.root), sd = $('.vz-side', this.root); this.P = {}; if (!tm) return; tm.innerHTML = sd.innerHTML = '';
      const make = (id, size, fixed) => {
        const p = V.PANELS[id], el = document.createElement('section'); el.className = `panel vz-p s-${size} ${fixed ? 'fix' : ''} vz-${id}`; el.dataset.id = id;
        el.innerHTML = `${fixed ? '' : `<div class="panel-t"><span>${p.title}</span><span class="mut vz-sub"></span><span class="vz-ctl"></span></div>`}<div class="vz-cv" ${p.keys === false ? '' : 'tabindex="0"'} role="group" aria-label="${p.title}"><canvas></canvas><canvas class="ov"></canvas><div class="vz-note" hidden></div></div><div class="lgd vz-lg" hidden></div>`;
        (p.side ? sd : tm).appendChild(el); const box = $('.vz-cv', el), [cv, ov] = $$('canvas', el);
        this.P[id] = { p, el, box, cv, ov, note: $('.vz-note', el), sub: $('.vz-sub', el), lg: $('.vz-lg', el), ctl: $('.vz-ctl', el) };
        if (p.controls) p.controls(this, this.P[id]);
        if (p.table && this.P[id].ctl) { const b = document.createElement('button'); b.className = 'lnk'; b.textContent = 'числа'; b.title = 'Те же данные таблицей'; b.onclick = () => this.table(id); this.P[id].ctl.appendChild(b); }
        if (id === 'quality' && this.info.names.length < 4) el.style.flex = `0 0 ${3 + this.info.names.length * 1.7}rem`; this.ro.observe(box); p.side ? this.sideEvents(this.P[id]) : this.timeEvents(this.P[id]);
      };
      make('over', 'm', true); this.list.filter((p) => !V.PANELS[p.id].side).forEach((p) => make(p.id, p.size)); make('axis', 'm', true);
      this.list.filter((p) => V.PANELS[p.id].side).forEach((p) => make(p.id, p.size));
      $('.vz-grid', this.root).classList.toggle('one', !sd.children.length); this.fetch(true); this.redraw();
    }
    save() { if (!this.o.panels) localStorage.setItem(this.key, JSON.stringify(this.list)); }
    menu(at) {
      $$('.vz-menu').forEach((m) => m.remove()); const m = document.createElement('div'); m.className = 'pop vz-menu'; m.setAttribute('role', 'dialog'); m.setAttribute('aria-label', 'Панели');
      const SZ = { s: 'низкая', m: 'средняя', l: 'высокая' };
      const paint = () => {
        const on = this.list.map((p) => p.id), row = (id) => { const p = this.list.find((q) => q.id === id), t = E.esc(V.PANELS[id].title);
          return `<div class="vz-mi"><label class="check"><input type="checkbox" data-on="${id}" ${p ? 'checked' : ''}><span>${t}</span></label>${p ? `<select data-sz="${id}" aria-label="Высота: ${t}">${V.SIZES.map((s) => `<option value="${s}" ${s === p.size ? 'selected' : ''}>${SZ[s]}</option>`).join('')}</select><button data-mv="${id}" data-d="-1" aria-label="Выше: ${t}">${icon('arrow-up')}</button><button data-mv="${id}" data-d="1" aria-label="Ниже: ${t}">${icon('arrow-down')}</button>` : ''}</div>`; };
        const grp = (side) => { const ids = [...on, ...this.avail.filter((x) => !on.includes(x))].filter((x) => !V.PANELS[x].fixed && !!V.PANELS[x].side === side); return ids.map(row).join(''); };
        m.innerHTML = `<b>По времени</b>${grp(false)}<b>Итоги</b>${grp(true)}<div class="vz-mi"><button class="btn ghost sm" data-def>Как было сначала</button></div>`;
        const redo = (f) => { const y = m.scrollTop, a = document.activeElement, key = a && m.contains(a) ? ['on', 'sz'].map((k) => a.dataset[k] && `[data-${k}="${a.dataset[k]}"]`).find(Boolean) || (a.dataset.mv && `[data-mv="${a.dataset.mv}"][data-d="${a.dataset.d}"]`) : null; f(); this.save(); this.panels(); paint(); m.scrollTop = y; const n = key && $(key, m); if (n) n.focus(); };
        $$('[data-on]', m).forEach((c) => (c.onchange = () => redo(() => { this.list = c.checked ? [...this.list, { id: c.dataset.on, size: 'm' }] : this.list.filter((p) => p.id !== c.dataset.on); })));
        $$('[data-sz]', m).forEach((c) => (c.onchange = () => redo(() => { this.list = this.list.map((p) => (p.id === c.dataset.sz ? { ...p, size: c.value } : p)); })));
        $$('[data-mv]', m).forEach((b) => (b.onclick = () => redo(() => {  // порядок меняется внутри своей колонки
          const side = !!V.PANELS[b.dataset.mv].side, own = this.list.filter((p) => !!V.PANELS[p.id].side === side), rest = this.list.filter((p) => !!V.PANELS[p.id].side !== side); this.list = [...V.move(own, b.dataset.mv, +b.dataset.d), ...rest]; })));
        $('[data-def]', m).onclick = () => redo(() => { this.list = V.layout(null, this.avail, this.standard()); });
      };
      paint(); document.body.appendChild(m); const r = at.getBoundingClientRect(); m.style.top = r.bottom + 6 + 'px'; m.style.left = Math.max(8, r.right - m.offsetWidth) + 'px'; $('input', m).focus();
      const close = (e) => { if (e.type === 'keydown' ? e.key === 'Escape' : !m.contains(e.target) && !at.contains(e.target) && e.target.isConnected) { m.remove(); document.removeEventListener('pointerdown', close); document.removeEventListener('keydown', close); if (e.type === 'keydown') at.focus(); } };
      setTimeout(() => { document.addEventListener('pointerdown', close); document.addEventListener('keydown', close); }, 0);
    }

    // ---------- состояние ----------
    setView(a, b) { this.view = V.clamp(a, b, this.info.duration); this.redraw(); this.fetch(); }
    setGain(k) { this.gain = Math.min(50, Math.max(.05, this.gain * k)); this.redraw(); }
    setSel(s) { this.sel = s; this.drop('pick'); this.redraw(); }
    setCh(c) { if (c === this.ch) return; this.ch = c; if (this.o.onCh) this.o.onCh(c); this.fetch(true); this.redraw(); }
    setCur(t) { if (t === this.cur) return; this.cur = t; this.overlay(); }
    chans() { return this.info.names.map((_, c) => c).filter((c) => !this.off.has(c)); }
    state(c, t) { const q = this.d.quality; return q ? V.inSpans(q.channels[c].spans, t) : null; }
    bad(c) { return (t) => { const s = this.state(c, t); return !!s && s.state !== 'ok' && s.state !== 'mains'; }; }

    // ---------- события мыши и клавиатуры ----------
    geom(q) { const dpr = CH.real() * CH.k(), w = q.cv.width, l = GUT * dpr, r = RPAD * dpr, [a, b] = this.view; return { dpr, l, r, w, h: q.cv.height, X: (t) => l + ((t - a) / (b - a)) * (w - l - r), T: (x) => a + ((x - l) / (w - l - r)) * (b - a) }; }
    timeEvents(q) {
      const box = q.box, at = (e) => { const r = box.getBoundingClientRect(); return [(e.clientX - r.left) * CH.real(), (e.clientY - r.top) * CH.real()]; }, over = q.p.whole;
      const T = (x) => { const G = this.geom(q); return over ? Math.max(0, Math.min(1, (x - G.l) / (G.w - G.l - G.r))) * this.info.duration : G.T(x); };
      box.addEventListener('wheel', (e) => { if (!this.info || e.ctrlKey) return; e.preventDefault(); const w = this.view[1] - this.view[0]; if (e.shiftKey || Math.abs(e.deltaX) > Math.abs(e.deltaY)) return this.setView(this.view[0] + Math.sign(e.deltaY || e.deltaX) * w * .15, this.view[1] + Math.sign(e.deltaY || e.deltaX) * w * .15); const [x] = at(e); this.view = V.zoom(this.view, Math.max(this.view[0], Math.min(this.view[1], T(x))), e.deltaY > 0 ? 1.25 : .8, this.info.duration); this.redraw(); this.fetch(); }, { passive: false });
      let drag = null;
      box.addEventListener('pointerdown', (e) => {
        if (e.button) return; const [x, y] = at(e), G = this.geom(q); box.focus({ preventScroll: true });
        if (q.p.pick && x < G.l) { const c = q.p.pick(this, y, G); if (c != null) this.setCh(c); return; }
        box.setPointerCapture(e.pointerId); const t = T(x);
        if (over) { const w = this.view[1] - this.view[0]; if (t < this.view[0] || t > this.view[1]) this.setView(t - w / 2, t + w / 2); drag = { x, view: this.view, over: true }; } else drag = { x, t, view: this.view, sel: (this.mode === 'sel') !== e.shiftKey, moved: false };
      });
      box.addEventListener('pointermove', (e) => {
        const [x, y] = at(e), G = this.geom(q); q.my = y;
        if (drag && drag.over) { const dt = ((x - drag.x) / (G.w - G.l - G.r)) * this.info.duration; this.setView(drag.view[0] + dt, drag.view[1] + dt); return; }
        if (drag && (drag.moved ||= Math.abs(x - drag.x) > 3 * G.dpr)) { box.classList.add('drag'); if (drag.sel) { const t = Math.max(0, Math.min(this.info.duration, T(x))); this.sel = [Math.min(drag.t, t), Math.max(drag.t, t)]; this.overlay(); } else { const dt = ((drag.x - x) / (G.w - G.l - G.r)) * (drag.view[1] - drag.view[0]); this.view = V.pan(drag.view, dt, this.info.duration); this.redraw(); this.fetch(); } }
        const t = T(x); this.setCur(x >= G.l && x <= G.w - G.r ? t : null); if (q.p.tip) V.tip(this.cur == null ? '' : q.p.tip(this, t, y, G), e.clientX, e.clientY);
      });
      const end = () => { box.classList.remove('drag'); if (drag && drag.sel && drag.moved) this.setSel(this.sel[1] - this.sel[0] > .05 ? this.sel : null); else if (drag && !drag.over && !drag.moved && this.sel && !(drag.t >= this.sel[0] && drag.t <= this.sel[1])) this.setSel(null); drag = null; };
      box.addEventListener('pointerup', end); box.addEventListener('pointercancel', end);
      box.addEventListener('pointerleave', () => { if (!drag) { this.setCur(null); V.tip(''); } });
      box.addEventListener('dblclick', (e) => { const [x] = at(e); if (x < this.geom(q).l) return; const s = this.sel, t = T(x); s && t >= s[0] && t <= s[1] ? this.setView(...s) : this.setView(0, this.info.duration); });
      box.addEventListener('keydown', (e) => {
        const w = this.view[1] - this.view[0], [a, b] = this.view, k = e.key, dur = this.info.duration, go = (d) => this.setView(a + d, b + d), mid = this.cur ?? (a + b) / 2;
        const f = { ArrowLeft: () => (e.shiftKey ? this.setCur(Math.max(a, mid - w / 100)) : go(-w * .2)), ArrowRight: () => (e.shiftKey ? this.setCur(Math.min(b, mid + w / 100)) : go(w * .2)), PageUp: () => go(-w), PageDown: () => go(w), Home: () => this.setView(0, w), End: () => this.setView(dur - w, dur), ArrowUp: () => this.setGain(1.4), ArrowDown: () => this.setGain(1 / 1.4),
          '+': () => { [this.view] = [V.zoom(this.view, mid, .7, dur)]; this.redraw(); this.fetch(); }, '-': () => { this.view = V.zoom(this.view, mid, 1.4, dur); this.redraw(); this.fetch(); }, Escape: () => this.setSel(null) }[k === '=' ? '+' : k];
        if (f && !e.ctrlKey && !e.altKey) { e.preventDefault(); f(); }
      });
    }
    sideEvents(q) {
      const at = (e) => { const r = q.box.getBoundingClientRect(); return [(e.clientX - r.left) * CH.real(), (e.clientY - r.top) * CH.real()]; };
      if (q.p.tip) { q.box.addEventListener('pointermove', (e) => V.tip(this.info && q.hit ? q.p.tip(this, ...at(e), q) || '' : '', e.clientX, e.clientY)); q.box.addEventListener('pointerleave', () => V.tip('')); }
      if (q.p.click) q.box.addEventListener('click', (e) => q.p.click(this, ...at(e), q));
      if (q.p.key) q.box.addEventListener('keydown', (e) => q.p.key(this, e, q));
    }

    // ---------- рисование ----------
    redraw() { if (this._raf) return; this._raf = requestAnimationFrame(() => { this._raf = 0; this.paint(); }); }
    overlay() { if (this._raf || this._oraf) return; this._oraf = requestAnimationFrame(() => { this._oraf = 0; this.over(); }); }
    paint() {
      if (!this.info || !this.alive || !this.P) return;
      if (!this.d.quality && !this.err.quality) this.need('quality');
      for (const q of Object.values(this.P)) {
        const { g, w, h, dpr } = CH.fit(q.cv); g.clearRect(0, 0, w, h); if (!q.p.side) this.tw = (w - (GUT + RPAD) * dpr);
        const r = q.p.draw(this, g, w, h, dpr, q);  // строка — почему рисовать нечего
        q.note.hidden = typeof r !== 'string'; if (typeof r === 'string') q.note.textContent = r;
      }
      this.over();
    }
    over() {
      if (!this.info || !this.alive || !this.P) return; const T = V.theme();
      for (const q of Object.values(this.P)) {
        if (q.p.side) continue; const { g, w, h, dpr } = CH.fit(q.ov); g.clearRect(0, 0, w, h); const G = this.geom(q);
        if (q.p.whole) { if (q.p.over) q.p.over(this, g, G, q); continue; }
        if (this.sel) { const x1 = Math.max(G.l, G.X(this.sel[0])), x2 = Math.min(w - G.r, G.X(this.sel[1])); if (x2 > x1) { g.fillStyle = T.tx; g.globalAlpha = .09; g.fillRect(x1, 0, x2 - x1, h); g.globalAlpha = .7; g.fillRect(x1, 0, dpr, h); g.fillRect(x2 - dpr, 0, dpr, h); g.globalAlpha = 1; } }
        if (this.cur != null && this.cur >= this.view[0] && this.cur <= this.view[1]) { const x = G.X(this.cur); g.strokeStyle = T.tx2; g.lineWidth = Math.max(1, dpr); g.beginPath(); g.moveTo(x, 0); g.lineTo(x, h); g.stroke(); }
        if (q.p.over) q.p.over(this, g, G, q);
      }
    }
    // фон панелей времени: сетка, этапы, разрывы
    back(g, G, o = {}) {
      const T = V.theme(), { dpr, l, r, w, h, X } = G, [a, b] = this.view;
      g.save(); g.beginPath(); g.rect(l, 0, w - l - r, h); g.clip();
      for (const s of this.info.segs) { if (s.b < a || s.a > b) continue; if (s.key !== 'rest') { g.fillStyle = V.condColor(this.info, s.key); g.globalAlpha = o.dim ? .04 : .075; g.fillRect(X(s.a), 0, X(s.b) - X(s.a), h); g.globalAlpha = 1; } }
      g.strokeStyle = T.grid; g.lineWidth = Math.max(1, dpr); for (const t of V.timeTicks(a, b, (w - l - r) / (84 * dpr)).at) { g.beginPath(); g.moveTo(X(t), 0); g.lineTo(X(t), h); g.stroke(); }
      for (const t of this.info.breaks) if (t >= a && t <= b) { g.strokeStyle = T.poor; g.setLineDash([2 * dpr, 3 * dpr]); g.beginPath(); g.moveTo(X(t), 0); g.lineTo(X(t), h); g.stroke(); g.setLineDash([]); }
      g.restore();
    }
    label(g, G, s, y, o = {}) { const T = V.theme(); V.font(g, G.dpr, o.size || 11.5, o.w || 500); g.fillStyle = o.color || T.tx; g.textAlign = 'left'; g.textBaseline = 'middle'; g.fillText(s, 12 * G.dpr, y, G.l - 18 * G.dpr); }

    // ---------- числа и файл ----------
    table(id) { const p = V.PANELS[id]; V.tableModal(p.title, p.table(this), `eeg-${this.sid}-${id}.csv`); }
    // Снимок того, что на экране: заголовок, источник и все панели.
    async png() {
      const T = V.theme(), grid = $('.vz-grid', this.root), R = grid.getBoundingClientRect(), s = Math.max(1.5, CH.real()), k = CH.k(), top = 58 * k, i = this.info, ps = Object.values(this.P), W = R.width, H = Math.max(...ps.map((q) => q.el.getBoundingClientRect().bottom + (q.p.side ? $('.vz-side', this.root).scrollTop : $('.vz-time', this.root).scrollTop))) - R.top + top + 12 * k;
      const c = document.createElement('canvas'); c.width = Math.round((W + 24 * k) * s); c.height = Math.round(H * s); const g = c.getContext('2d'); g.scale(s, s); g.fillStyle = T.bg; g.fillRect(0, 0, W + 24 * k, H); g.translate(12 * k, 0);
      const txt = (t, x, y, z, col, w = 400, max) => { g.font = `${w} ${z * k}px ${T.ff}`; g.fillStyle = col; g.textAlign = 'left'; g.textBaseline = 'alphabetic'; g.fillText(t, x, y, max); };
      txt(i.title, 0, 24 * k, 17, T.tx, 600); txt(`${new Date(i.started * 1000).toLocaleString('ru-RU')} · ${V.fmtT(this.view[0], .1)}–${V.fmtT(this.view[1], .1)} · ${i.unit}${i.simulated ? ' · синтетика, не измерение человека' : ''} · ${i.id}`, 0, 43 * k, 11.5, i.simulated ? T.fair : T.tx2);
      for (const q of ps) {
        const b = q.el.getBoundingClientRect(), sc = (q.p.side ? $('.vz-side', this.root) : $('.vz-time', this.root)).scrollTop, x = b.left - R.left, y = b.top - R.top + sc + top;
        g.fillStyle = T.s1; g.strokeStyle = T.line2; g.beginPath(); g.roundRect(x, y, b.width, b.height, 10 * k); g.fill(); g.stroke();
        if (q.sub) { txt(q.p.title, x + 13 * k, y + 21 * k, 11.5, T.tx2); const w = g.measureText(q.p.title).width; txt(q.sub.textContent, x + 13 * k + w + 12 * k, y + 21 * k, 11, T.tx3, 400, Math.max(10, b.width - w - 34 * k)); }
        for (const cv of q.h3 ? [q.h3.cv] : [q.cv, q.ov]) { const v = cv.getBoundingClientRect(); if (cv.width > 1) g.drawImage(cv, v.left - R.left, v.top - R.top + sc + top, v.width, v.height); }
        if (!q.note.hidden) txt(q.note.textContent, x + 16 * k, y + b.height / 2, 11.5, T.tx3, 400, b.width - 32 * k);
        if (!q.lg.hidden) { let lx = x + 14 * k; const ly = q.lg.getBoundingClientRect(); $$('span', q.lg).forEach((n) => { const i0 = $('i', n), yy = n.getBoundingClientRect().top - R.top + sc + top + 12 * k; lx = n.getBoundingClientRect().left - R.left; if (i0) { g.fillStyle = getComputedStyle(i0).backgroundColor; g.fillRect(lx, yy - 7 * k, 9 * k, 4 * k); lx += 14 * k; } txt(n.textContent, lx, yy, 11, T.tx2, 400, ly.right - R.left - lx); }); }
      }
      const blob = await new Promise((ok) => c.toBlob(ok, 'image/png')); V.saveBlob(blob, `eeg-${this.sid}-вид.png`); return [c.width, c.height, blob.size];
    }
    close() { this.gen++; this.ro.disconnect(); clearTimeout(this._ft); V.tip(''); $$('.vz-menu').forEach((m) => m.remove()); }
  }
  V.saveBlob = (blob, name) => { const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = name; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 5000); };
  V.Explorer = Explorer;

  // ---------- экран «Исследователь» ----------
  let X = null, list = [], want = null;
  async function show() {
    list = (await E.api('/api/sessions')).sessions.filter((s) => s.has_raw !== false && (s.n_samples || 0) > s.fs);
    const pick = $('#exPick'), box = $('#exBody'), day = (t) => new Date(t * 1000).toLocaleString('ru-RU', { day: '2-digit', month: 'short', hour: '2-digit', minute: '2-digit' });
    if (!list.length) { pick.innerHTML = ''; if (X) { X.close(); X = null; } box.innerHTML = E.empty('wave', 'Записей пока нет', 'Проведите опыт с записью: сигнал, спектры и карты появятся здесь.', null, ['К экспериментам', 'experiments']); return; }
    const id = list.some((s) => s.id === want) ? want : list[0].id; want = id;
    pick.innerHTML = list.map((s) => `<option value="${s.id}" ${s.id === id ? 'selected' : ''}>${E.esc(s.title || 'Запись')} · ${day(s.started)} · ${E.fmtDur((s.n_samples || 0) / s.fs)}</option>`).join('');
    if (X && X.sid === id && X.info) return X.redraw();
    if (!X) X = new Explorer(box, { onCh: (c) => (E.selCh = c) });
    await X.open(id); const s = X.info; $('#exSim').classList.toggle('hidden', !(s && s.simulated));
  }
  $('#exPick').onchange = E.guard(async (e) => { want = e.target.value; await show(); });
  E.openExplorer = (sid) => { want = sid; E.view === 'explorer' ? E.guard(show)() : E.show('explorer'); };
  $('#exBack').onclick = () => (want ? E.openRecord(want) : E.show('records'));
  E.explorer = () => X;
  E.on('view', (v) => { V.tip(''); if (v === 'explorer') E.guard(show)(); else $$('.vz-menu').forEach((m) => m.remove()); });
  E.on('profile', () => { want = null; if (X) { X.close(); X = null; $('#exBody').innerHTML = ''; } if (E.view === 'explorer') E.guard(show)(); });
  E.on('theme', () => X && X.redraw());
})();
