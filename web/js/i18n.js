// Перевод на границе вывода: тексты страницы, подсказки, холсты. Исходные строки русские и служат ключами; каталог приходит с сервера (/i18n/<язык>.js).
// Сервер подключает этот файл только для языков, кроме русского: в русском интерфейсе ничего не наблюдается и не подменяется.
// Алгоритм тот же, что в eeg_studio/i18n.py (описание там); общие примеры для обоих — tests/i18n_vectors.json.
(function (root) {
  const S = '\\t\\r\\n\\u00a0\\u202f\\u2009', WS = `[ ${S}]+`, WSG = new RegExp(WS, 'g');
  const EDGE = new RegExp(`^([ ${S},;:·—–]*)([\\s\\S]*?)([ ${S}.,;:…·—–]*)$`), TRIM = new RegExp(`^(${WS})?([\\s\\S]*?)(${WS})?$`);
  const CYR = /[А-Яа-яЁё]/, CYRG = /[А-Яа-яЁё]/g, NEED = /[А-Яа-яЁё]|[0-9],[0-9]/, DEC = /(?<![0-9,])([0-9]+),([0-9]+)(?![0-9,])/g;
  const SLOT = /\{([0-9]+)((?:\|[^{}|]*)*)\}/g, SLOT1 = /\{([0-9]+)((?:\|[^{}|]*)*)\}/, WORD = /[0-9A-Za-zА-Яа-яЁё\u0301]+(?:-[0-9A-Za-zА-Яа-яЁё]+)*/g;
  const SPLIT = [/([\r\n]+)/, /((?<=[.!?…])[ \u00a0]+(?=[^a-zа-яё]))/, /( · )/, /(; )/, /(: )/, /( [—–] )/, /( ?[()«»“”] ?)/, /(, )/, /( [/→+|] )/, /(\/)/];
  const MAX_DEPTH = 6, MAX_TRY = 40, MAX_PHRASE = 14, MAX_RUN = 6, MAX_WORK = 150;
  const FILL = new RegExp('( ?)' + SLOT.source, 'g');
  const TAIL = /^([\s\S]*[.:;,…]) ?\{([0-9]+)[^{}]*\}$/, norm = (s) => EDGE.exec(s.replace(WSG, ' '))[2];
  const count = (s) => (s.match(CYRG) || []).length, quotes = (s) => s.replace(/«/g, '“').replace(/»/g, '”');
  const swap = (s) => { const a = s.slice(0, 1); return (a !== a.toLowerCase() ? a.toLowerCase() : a.toUpperCase()) + s.slice(1); };
  const like = (t, v) => (t[0] !== t[0].toLowerCase() ? v.slice(0, 1).toUpperCase() : v.slice(0, 1).toLowerCase()) + v.slice(1);
  const rx = (s) => s.replace(/([\\^$.*+?()[\]{}|/-])/g, '\\$1');

  function pattern(key) {
    const bits = key.split(SLOT1), texts = bits.filter((_, i) => i % 3 === 0), n = texts.length - 1; let out = '';
    for (let i = 0; i <= n; i++) {
      const b = texts[i];
      if (i < n && b.endsWith(' ')) out += rx(b.slice(0, -1)) + '(?: ([\\s\\S]*?))?';
      else if (i < n && !i && !b && texts[1].startsWith(' ')) { out += '(?:([\\s\\S]*?) )?'; texts[1] = texts[1].slice(1); }
      else out += rx(b) + (i < n ? '([\\s\\S]*?)' : '');
    }
    return `^${out}$`;
  }
  function template(key, value) {
    const bits = key.split(SLOT1), lits = bits.filter((b, i) => i % 3 === 0 && b);
    return { key, value, lits: lits.map((b) => b.trim()), order: bits.filter((_, i) => i % 3 === 1).map(Number), rx: null,
      anchor: lits.reduce((a, b) => (b.length > a.length ? b : a), '').replace(/[0-9]+/g, '0').trim(), weight: lits.reduce((a, b) => a + b.replace(/ /g, '').length, 0) };
  }
  function match(t, s, greedy) {
    let i = 0;
    for (const b of t.lits) { i = s.indexOf(b, i); if (i < 0) return null; i += b.length; }
    if (greedy) return new RegExp(pattern(t.key).replaceAll('[\\s\\S]*?', '[\\s\\S]*')).exec(s);  // второе прочтение: первые подстановки забирают больше
    return (t.rx ||= new RegExp(pattern(t.key))).exec(s);
  }
  const fill = (value, parts) => value.replace(FILL, (all, sp, n, f, at) => {
    const x = parts[+n] ?? ''; if (!f) return x || !',.;:)!?'.includes(value.charAt(at + all.length)) ? sp + x : '';
    const forms = f.slice(1).split('|'); return sp + (x.replace(/[^0-9.-]/g, '') === '1' ? forms[0] : forms[forms.length - 1]);
  }).replace(/ {2,}/g, ' ').trim();

  class Catalogue {
    constructor(entries, decimal = '.') {
      this.exact = new Map(); this.templates = []; this.decimal = decimal; this.guard = new Set(); this.missing = new Map(); this._shape = new Map(); this._memo = new Map(); this._cache = new Map();
      const all = { ...entries };
      for (const [k, v] of Object.entries(entries)) {  // пустая подстановка в конце уносит с собой и точку
        const m = TAIL.exec(k), s = m && norm(m[1]); if (m && !(s in all)) all[s] = norm(v.replace(new RegExp(`\\{${m[2]}(\\|[^{}]*)?\\}`, 'g'), ''));
      }
      for (const [k, v] of Object.entries(all)) { if (SLOT1.test(k)) this.templates.push(template(k, v)); else this.exact.set(k, v); }
      this.templates.sort((a, b) => b.weight - a.weight || (a.key < b.key ? -1 : a.key > b.key ? 1 : 0));
    }
    protect(...names) {
      let added = false;
      for (const n of names) { if (!n || !CYR.test(n)) continue; const k = n.replace(WSG, ' ').trim(); if (!this.guard.has(k)) { this.guard.add(k); added = true; } }
      if (added) { this._memo.clear(); this._cache.clear(); }
    }
    tr(text) {
      if (!text || !NEED.test(text)) return text;
      const hit = this._cache.get(text); if (hit !== undefined) return hit;
      this._work = 0; this._deep = new Map();
      const [, a = '', core, b = ''] = TRIM.exec(text), [v, left] = this._find(core, 0);
      if (left && this.missing.size < 2000) this.missing.set(core, (this.missing.get(core) || 0) + 1);
      if (this._cache.size > 20000) { this._cache.clear(); this._memo.clear(); }
      const out = a + v + b; this._cache.set(text, out); return out;
    }
    _num(t) { return quotes(t.replace(DEC, (_, a, b) => a + this.decimal + b)); }
    _lookup(t) {
      let v = this.exact.get(t);
      if (v === undefined && t && (v = this.exact.get(swap(t))) !== undefined && !/^(?:[A-Z][A-Z0-9]|I\b)/.test(v)) v = like(t, v);
      return v;
    }
    _find(raw, depth) {
      if (!CYR.test(raw)) return [this._num(raw), 0];
      if (this.guard.has(raw)) return [raw, 0];
      const deep = depth + ' ' + raw, hit = this._memo.get(raw) || this._deep.get(deep); if (hit) return hit;
      const [, a, t0, b] = EDGE.exec(raw), t = t0.replace(WSG, ' ');
      if (this.guard.has(t)) return [raw, 0];
      const v = this._lookup(t), r = v !== undefined ? [v, 0] : this._best(t, raw.slice(a.length, raw.length - b.length), depth), res = [this._num(a) + r[0] + b, r[1]];
      if (depth < 3 && this._work <= MAX_WORK) this._memo.set(raw, res); else this._deep.set(deep, res);
      return res;
    }
    _best(t, orig, depth) {
      let best = [this._num(orig), count(orig)]; if (depth >= MAX_DEPTH) return best;
      if (++this._work > MAX_WORK) { const r = this._phrases(t); return r[1] < best[1] ? r : best; }  // незнакомый длинный текст: перебор вариантов не должен задерживать экран
      best = this._template(t, depth, best); if (!best[1]) return best;
      for (const r of SPLIT) {
        let bits = orig.split(r); if (bits.length < 3) continue;
        if (r === SPLIT[1]) bits = this._runs(bits, depth);
        const got = bits.map((x, i) => (Array.isArray(x) ? x : i % 2 ? [quotes(x), 0] : this._find(x, depth + 1))), left = got.reduce((s, g) => s + g[1], 0);
        if (left < best[1]) best = [got.map((g) => g[0]).join(''), left];
        if (!left) return best;
      }
      const r = this._phrases(t); return r[1] < best[1] ? r : best;
    }
    _template(t, depth, best) {
      let tried = 0;
      for (const key of [t, swap(t)]) {
        for (const tpl of this._candidates(key)) {
          const m = match(tpl, key); if (!m) continue;
          if (++tried > MAX_TRY) break;
          let [parts, left] = this._parts(tpl, m, depth);
          if (left && tpl.order.length > 1) {
            const w = match(tpl, key, true);
            if (w.some((x, i) => i && x !== m[i])) { const more = this._parts(tpl, w, depth); if (more[1] < left) [parts, left] = more; }
          }
          if (left < best[1]) { const out = fill(tpl.value, parts); best = [key === t ? out : like(t, out), left]; }
          if (!left) return best;
        }
      }
      return best;
    }
    _parts(tpl, m, depth) {
      const parts = {}; let left = 0;
      tpl.order.forEach((n, i) => { const [p, k] = this._find(m[i + 1] ?? '', depth + 1); parts[n] = p; left += k; });
      return [parts, left];
    }
    _runs(bits, depth) {  // несколько предложений подряд бывают одной строкой каталога
      const out = []; let i = 0;
      while (i < bits.length) {
        let j = Math.min(bits.length, i + 2 * MAX_RUN - 1), hit = false;
        for (; j > i + 2; j -= 2) {
          const [, a, core, b] = EDGE.exec(bits.slice(i, j).join('')), t = core.replace(WSG, ' '), v = this._lookup(t), r = v !== undefined ? [v, 0] : this._template(t, depth, ['', 1]);
          if (!r[1]) { out.push([a + r[0] + b, 0]); i = j; hit = true; break; }
        }
        if (!hit) out.push(bits[i++]);
        if (i < bits.length) out.push(bits[i++]);
      }
      return out;
    }
    _candidates(t) {
      const shape = t.replace(/[0-9]+/g, '0'); let hit = this._shape.get(shape);
      if (!hit) { hit = this.templates.filter((x) => shape.includes(x.anchor)); if (this._shape.size > 5000) this._shape.clear(); this._shape.set(shape, hit); }
      return hit;
    }
    _phrases(t) {
      const w = [...t.matchAll(WORD)].map((m) => [m.index, m.index + m[0].length]); let out = '', at = 0, i = 0, left = 0;
      while (i < w.length) {
        let j = Math.min(w.length, i + MAX_PHRASE) - 1;
        for (; j >= i; j--) {
          const p = t.slice(w[i][0], w[j][1]), v = this.guard.has(p) ? p : CYR.test(p) ? this._lookup(p) : undefined;
          if (v !== undefined) { out += this._num(t.slice(at, w[i][0])) + v; at = w[j][1]; break; }
        }
        if (j >= i) { i = j + 1; continue; }
        const p = t.slice(w[i][0], w[i][1]); left += count(p); out += this._num(t.slice(at, w[i][0])) + p; at = w[i][1]; i++;
      }
      return [out + this._num(t.slice(at)), left];
    }
  }
  root.EEG_I18N = { Catalogue, NEED };

  // ---------- страница ----------
  const data = root.EEG_I18N_DATA, doc = root.document;
  if (!data || !doc || !root.MutationObserver) return;
  const cat = new Catalogue(data.entries, data.decimal), tr = (s) => cat.tr(s), ATTRS = ['title', 'placeholder', 'aria-label', 'alt', 'label'], SKIP = { SCRIPT: 1, STYLE: 1, TEXTAREA: 1 };
  const off = (el) => !el || !!el.closest('[translate=no]');
  const text = (n) => { const v = n.data; if (NEED.test(v) && !(n.parentNode && SKIP[n.parentNode.nodeName])) { const t = tr(v); if (t !== v) n.data = t; } };
  const attrs = (el) => {
    for (const a of ATTRS) { const v = el.getAttribute(a); if (v && NEED.test(v)) { const t = tr(v); if (t !== v) el.setAttribute(a, t); } }
    if (el.nodeName === 'INPUT' && (el.type === 'button' || el.type === 'submit' || el.hasAttribute('data-tr')) && NEED.test(el.value)) el.value = tr(el.value);
  };
  function walk(n) {
    if (n.nodeType === 3) return text(n);
    if (n.nodeType !== 1 || SKIP[n.nodeName] || n.getAttribute('translate') === 'no') return;
    attrs(n); for (let c = n.firstChild; c; c = c.nextSibling) walk(c);
  }
  const start = () => {
    walk(doc.documentElement);
    new MutationObserver((list) => {
      for (const m of list) {
        if (m.type === 'childList') { if (m.addedNodes.length && !off(m.target)) m.addedNodes.forEach(walk); }
        else if (m.type === 'characterData') { if (NEED.test(m.target.data) && !off(m.target.parentElement)) text(m.target); }
        else { const v = m.target.getAttribute(m.attributeName); if (v && NEED.test(v) && !off(m.target)) attrs(m.target); }
      }
    }).observe(doc.documentElement, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ATTRS });
  };
  start();
  const P = root.CanvasRenderingContext2D.prototype;
  for (const f of ['fillText', 'strokeText', 'measureText']) { const was = P[f]; P[f] = function (s, ...a) { return was.call(this, typeof s === 'string' && NEED.test(s) ? tr(s) : s, ...a); }; }
  // даты: код просит русский вид, здесь подставляется вид выбранного языка
  for (const f of ['toLocaleString', 'toLocaleDateString', 'toLocaleTimeString']) {
    const was = Date.prototype[f], day = { day: '2-digit', month: 'short', year: 'numeric' };
    Date.prototype[f] = function (l, o) { return was.call(this, !l || /^ru/.test(l) ? data.locale : l, o || (f === 'toLocaleDateString' ? day : f === 'toLocaleString' ? { ...day, hour: '2-digit', minute: '2-digit' } : o)); };
  }
  Object.assign(root.EEG_I18N, { lang: data.lang, tr, protect: (...n) => cat.protect(...n), missing: () => Object.fromEntries(cat.missing) });
})(globalThis);
