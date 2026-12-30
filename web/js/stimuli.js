// Параметрические стимулы P5/P6: `вид:ключ=значение;...` (тот же разбор, что в stimuli.py). Только статичные контуры и медленное
// движение; мерцания нет. Звук: WebAudio, пик не выше 0.25 (−12 dBFS), плавное нарастание/затухание 50 мс.
(function () {
  const E = EEG, LIMIT = 0.25;
  const parse = (spec) => { const i = spec.indexOf(':'); const kind = spec.slice(0, i), p = {}; spec.slice(i + 1).split(';').filter(Boolean).forEach((kv) => { const j = kv.indexOf('='); p[kv.slice(0, j)] = kv.slice(j + 1); }); return { kind, p }; };
  E.isSpec = (id) => typeof id === 'string' && id.includes(':');
  E.specKind = (id) => (E.isSpec(id) ? parse(id).kind : '');
  E.isAudioSpec = (id) => ['tone', 'rhythm', 'melody', 'speech'].includes(E.specKind(id));
  const f = (v, d) => (v === undefined ? d : parseFloat(v));
  const SH = {
    circle: (s) => `<circle cx="50" cy="50" r="${s * 50}"/>`,
    square: (s) => `<rect x="${50 - s * 50}" y="${50 - s * 50}" width="${s * 100}" height="${s * 100}" rx="2"/>`,
    triangle: (s) => `<path d="M50 ${50 - s * 55} L${50 + s * 55} ${50 + s * 45} H${50 - s * 55} Z" stroke-linejoin="round"/>`,
    cross: (s) => `<path d="M${50 - s * 50} 50H${50 + s * 50}M50 ${50 - s * 50}V${50 + s * 50}"/>`,
    line: (s) => `<path d="M${50 - s * 50} ${50 + s * 50}L${50 + s * 50} ${50 - s * 50}"/>`,
  };
  const ARROW = { left: [-1, 0], right: [1, 0], up: [0, -1], down: [0, 1], ul: [-1, -1], ur: [1, -1], dl: [-1, 1], dr: [1, 1] };
  const svg = (body, vb = '0 0 100 100') => `<svg class="glyph stim" viewBox="${vb}" aria-hidden="true">${body}</svg>`;
  const R = {
    btn: (p) => svg(`<rect x="14" y="30" width="72" height="40" rx="10"/><text x="50" y="57" text-anchor="middle" font-size="22" fill="currentColor" stroke="none">${E.esc((p.id || '').toUpperCase())}</text>`),
    slider: (p) => { const x = p.dir === 'up' ? 78 : p.dir === 'down' ? 22 : 50; return svg(`<path d="M10 50H90"/><circle cx="${x}" cy="50" r="9" fill="currentColor"/>`); },
    arrow: (p) => { const [dx, dy] = ARROW[p.dir] || [0, 0], k = 34; const x2 = 50 + dx * k, y2 = 50 + dy * k; const a = Math.atan2(dy, dx), h = 12; const hx = (t) => x2 - Math.cos(a + t) * h, hy = (t) => y2 - Math.sin(a + t) * h; return svg(`<path d="M${50 - dx * k * .6} ${50 - dy * k * .6}L${x2} ${y2}M${hx(.5)} ${hy(.5)}L${x2} ${y2}L${hx(-.5)} ${hy(-.5)}"/>`); },
    word: (p) => svg(`<text x="50" y="58" text-anchor="middle" font-size="${(p.t || '').length > 4 ? 18 : 34}" fill="currentColor" stroke="none">${E.esc(p.t || '')}</text>`),
    // задания: ряд стрелок, слово цветом, знак или пример в рамке
    flank: (p) => svg((p.t || '').split('').map((c, i) => { const x = 20 + i * 40, d = c === 'L' ? -1 : 1; return `<path d="M${x - 13 * d} 50H${x + 13 * d}M${x + 3 * d} 40L${x + 13 * d} 50L${x + 3 * d} 60"/>`; }).join(''), '0 0 200 100'),
    cword: (p) => { const t = E.t ? E.t(p.t || '') : p.t || ''; return `<svg class="glyph stim ink-${E.esc(p.c || '')}" viewBox="0 0 200 100" aria-hidden="true"><text x="100" y="62" text-anchor="middle" font-size="40" font-weight="600" fill="currentColor" stroke="none">${E.esc(t)}</text></svg>`; },
    sign: (p) => { const t = p.t || '', n = t.length, fr = p.k === 'square' ? '<rect x="62" y="12" width="76" height="76" rx="2"/>' : p.k === 'diamond' ? '<path d="M100 2L148 50L100 98L52 50Z" stroke-linejoin="round"/>' : ''; const fs = n > 9 ? 30 : n > 3 ? 34 : 46; return svg(`${fr}<text x="100" y="${50 + fs * .35}" text-anchor="middle" font-size="${fs}" fill="currentColor" stroke="none">${E.esc(t)}</text>`, '0 0 200 100'); },
    patch: (p) => { const l = f(p.lum, .5), s = f(p.size, .3) * 100; const col = p.hue === undefined ? `hsl(0 0% ${l * 100}%)` : `hsl(${p.hue} 75% ${35 + l * 25}%)`; return svg(`<rect x="${50 - s / 2}" y="${50 - s / 2}" width="${s}" height="${s}" fill="${col}" stroke="none"/>`); },
    grating: (p) => { const c = f(p.con, .8), sf = f(p.sf, 2), ori = f(p.ori, 0); const id = 'g' + Math.random().toString(36).slice(2, 7); const w = 100 / (sf * 2); return svg(`<defs><pattern id="${id}" width="${w * 2}" height="100" patternUnits="userSpaceOnUse" patternTransform="rotate(${ori})"><rect width="${w}" height="100" fill="currentColor" opacity="${c.toFixed(2)}" stroke="none"/></pattern><clipPath id="${id}c"><circle cx="50" cy="50" r="40"/></clipPath></defs><g clip-path="url(#${id}c)"><rect x="-30" y="-30" width="160" height="160" fill="url(#${id})" stroke="none"/></g><circle cx="50" cy="50" r="40" fill="none"/>`); },
    shape: (p) => { const s = f(p.size, .3), x = f(p.x, 0) * 100, y = f(p.y, 0) * 100; return svg(`<g transform="translate(${x} ${y})">${(SH[p.k] || SH.circle)(s)}</g>`); },
    motion: (p) => { const [dx, dy] = ARROW[p.dir] || [1, 0], sp = f(p.speed, .12), dur = Math.max(2, 0.8 / sp); return svg(`<circle r="7" cx="50" cy="50" fill="currentColor"><animateTransform attributeName="transform" type="translate" values="${-dx * 35} ${-dy * 35};${dx * 35} ${dy * 35}" dur="${dur}s" repeatCount="indefinite"/></circle>`); },
    face: (p) => { const s = (parseInt(p.seed, 10) || 1); const e = 14 + (s % 3) * 3, m = 6 + (s % 4) * 3, nose = 4 + (s % 2) * 4; return svg(`<ellipse cx="50" cy="50" rx="${28 + s % 3 * 3}" ry="36"/><circle cx="${50 - e}" cy="42" r="3"/><circle cx="${50 + e}" cy="42" r="3"/><path d="M50 46v${nose + 6}"/><path d="M${50 - m} 68Q50 ${72 + s % 3 * 3} ${50 + m} 68"/>`); },
    scene: (p) => svg({ sea: '<path d="M8 60Q22 52 36 60T64 60T92 60M8 72Q22 64 36 72T64 72T92 72"/><circle cx="74" cy="30" r="9"/>', mountain: '<path d="M6 80L34 30L52 58L66 40L94 80Z" stroke-linejoin="round"/>', field: '<path d="M6 62H94M16 80L26 62M42 80L50 62M70 80L74 62"/><circle cx="26" cy="30" r="9"/>', night: '<path d="M60 20a22 22 0 1 0 14 40A18 18 0 0 1 60 20z"/><path d="M20 30h1M34 18h1M30 46h1M80 24h1"/>' }[p.k] || ''),
    obj: (p) => E.glyph(p.k || ''),
    animal: (p) => svg({ cat: '<path d="M26 74V40L36 26L46 38H54L64 26L74 40V74Z" stroke-linejoin="round"/><path d="M42 54h.5M58 54h.5"/>', fish: '<path d="M14 50Q40 24 64 50Q40 76 14 50zM64 50L88 34V66Z" stroke-linejoin="round"/>', bird: '<path d="M16 58Q40 26 62 46L88 38L70 56Q50 78 16 58Z" stroke-linejoin="round"/>', dog: '<path d="M20 70V48L34 36H56L66 48H82V70Z" stroke-linejoin="round"/><path d="M34 36L28 56"/>' }[p.k] || ''),
    // кисть: четыре пальца и большой сгибаются медленно, контур той же толщины; период s секунд
    hand: (p) => { const go = p.move === 'grasp', d = Math.max(2, f(p.s, 4)); const fin = (x, y, l) => { const a = `M${x} ${y}V${y - l}`, b = `M${x} ${y}V${y - l * .3}`; return `<path d="${a}">${go ? `<animate attributeName="d" values="${a};${b};${a}" keyTimes="0;.5;1" calcMode="spline" keySplines=".4 0 .6 1;.4 0 .6 1" dur="${d}s" repeatCount="indefinite"/>` : ''}</path>`; };
      return svg(`<path d="M30 52V72Q30 90 48 90H56Q72 90 72 72V52Z" stroke-linejoin="round"/>${fin(34, 50, 26)}${fin(46, 50, 34)}${fin(58, 50, 32)}${fin(69, 50, 23)}<path d="M30 66L16 50">${go ? `<animate attributeName="d" values="M30 66L16 50;M30 66L24 58;M30 66L16 50" keyTimes="0;.5;1" dur="${d}s" repeatCount="indefinite"/>` : ''}</path>`); },
    breath: (p) => { const a = f(p.in, 4), b = f(p.out, 6), t = a + b; return svg(`<circle cx="50" cy="50" r="14"><animate attributeName="r" values="14;34;14" keyTimes="0;${(a / t).toFixed(3)};1" calcMode="spline" keySplines=".4 0 .6 1;.4 0 .6 1" dur="${t}s" repeatCount="indefinite"/></circle><circle cx="50" cy="50" r="38" opacity=".25"/>`); },
    asset: (p) => `<img class="glyph stim asset" data-asset="${E.esc(p.id || '')}" alt="">`,
    tone: () => svg('<path d="M10 50Q22 22 34 50T58 50T82 50"/>'),
    rhythm: (p) => svg((p.p || '').split('').map((c, i, a) => (c === 'x' ? `<circle cx="${12 + i * (76 / Math.max(1, a.length - 1))}" cy="50" r="5" fill="currentColor"/>` : '')).join('') + '<path d="M8 66H92" opacity=".4"/>'),
    melody: (p) => { const n = (p.n || '').split(',').map(Number); const lo = Math.min(...n), hi = Math.max(...n) || lo + 1; return svg(n.map((m, i) => `<circle cx="${14 + i * (72 / Math.max(1, n.length - 1))}" cy="${70 - (m - lo) / Math.max(1, hi - lo) * 40}" r="5" fill="currentColor"/>`).join('')); },
    speech: () => svg('<path d="M20 40V60H34L54 74V26L34 40Z" stroke-linejoin="round"/><path d="M64 38a16 16 0 0 1 0 24M72 30a28 28 0 0 1 0 40"/>'),
  };
  E.stim = (spec) => { try { const { kind, p } = parse(spec); return (R[kind] || (() => ''))(p); } catch (e) { return ''; } };

  // изображения реестра отдаются API с токеном, поэтому загружаются через fetch и подставляются как blob
  const loadAssets = () => document.querySelectorAll('img[data-asset]:not([src])').forEach((im) => {
    fetch('/api/assets/' + encodeURIComponent(im.dataset.asset) + '/file', { headers: { 'X-EEG-Token': E.token } }).then((r) => (r.ok ? r.blob() : Promise.reject())).then((b) => { im.src = URL.createObjectURL(b); }).catch(() => {});
  });
  new MutationObserver(loadAssets).observe(document.documentElement, { childList: true, subtree: true });

  // ---------- звук ----------
  let ctx = null;
  const hz = (m) => 440 * Math.pow(2, (m - 69) / 12);
  function osc(c, type, f, t0, dur, lvl, dest, ramp) {
    const o = c.createOscillator(), g = c.createGain(); o.type = type; o.frequency.value = f; o.connect(g); g.connect(dest);
    const v = Math.min(lvl, LIMIT), fade = ramp || Math.min(0.05, dur / 3);
    g.gain.setValueAtTime(0, t0); g.gain.linearRampToValueAtTime(v, t0 + fade); g.gain.setValueAtTime(v, t0 + dur - fade); g.gain.linearRampToValueAtTime(0, t0 + dur);
    o.start(t0); o.stop(t0 + dur + 0.02);
  }
  E.stopStim = () => { try { window.speechSynthesis && window.speechSynthesis.cancel(); } catch (e) { /* без речи */ } };
  // Когда звук прозвучит по часам браузера: по отметке звукового вывода, без неё по заявленной браузером задержке. Физический звук не измерен.
  // Отметка вывода бывает устаревшей (вывод только что проснулся или компьютер перегружен): звук не может прозвучать раньше, чем его заказали, и на секунды позже — тогда по заявленной задержке.
  const perfAt = (c, t) => {
    const s = c.getOutputTimestamp ? c.getOutputTimestamp() : null, now = performance.now(), ahead = (t - c.currentTime) * 1000;
    const at = s && s.performanceTime > 0 ? s.performanceTime + (t - s.contextTime) * 1000 : NaN, lag = at - now - ahead;
    return lag > -50 && lag < 1000 ? at : now + ahead + (c.outputLatency || c.baseLatency || 0) * 1000;
  };
  E.warmAudio = () => { try { ctx = ctx || new (window.AudioContext || window.webkitAudioContext)(); if (ctx.state === 'suspended') ctx.resume(); } catch (e) { /* без звука */ } };
  E.audioInfo = () => (ctx ? { audio_base_ms: Math.round((ctx.baseLatency || 0) * 1e4) / 10, audio_out_ms: Math.round((ctx.outputLatency || 0) * 1e4) / 10, audio_rate: Math.round(ctx.sampleRate) } : null);
  // Возвращает длительность, мс. Журнал воспроизведения (старт, длительность) отдаёт вызывающий код. at — желаемый момент по performance.now().
  E.playStim = (spec, at) => {
    const { kind, p } = parse(spec);
    if (kind === 'speech') {
      if (!('speechSynthesis' in window)) return 0;
      // только голос самого компьютера: сетевой отправил бы слово наружу и без интернета промолчал бы
      const voice = window.speechSynthesis.getVoices().find((v) => v.localService && v.lang.toLowerCase().startsWith('ru'));
      if (!voice) { if (E.toast) E.toast('На компьютере нет русского голоса: слово не прозвучало', true); return 0; }
      const u = new SpeechSynthesisUtterance(p.t || ''); u.voice = voice; u.lang = voice.lang; u.volume = 0.4; window.speechSynthesis.speak(u); return 1200;
    }
    ctx = ctx || new (window.AudioContext || window.webkitAudioContext)();
    const c = ctx, now = Math.max(c.currentTime + (at ? 0.005 : 0.05), at ? c.currentTime + (at - perfAt(c, c.currentTime)) / 1000 : 0), dest = c.createGain(); dest.gain.value = 1; dest.connect(c.destination); E.lastSound = { at: perfAt(c, now) };
    if (kind === 'tone') { const ms = f(p.ms, 2000); osc(c, 'sine', f(p.f, 440), now, ms / 1000, f(p.lvl, .2), dest, p.ramp && f(p.ramp) / 1000); return ms; }
    if (kind === 'rhythm') { const beat = 60 / f(p.bpm, 100) / 2; (p.p || '').split('').forEach((ch, i) => { if (ch === 'x') osc(c, 'sine', 330, now + i * beat, 0.08, 0.2, dest); }); return ((p.p || '').length * beat) * 1000; }
    const notes = (p.n || '').split(',').map(Number), type = p.timbre === 'saw' ? 'sawtooth' : p.timbre === 'square' ? 'square' : 'sine';
    notes.forEach((m, i) => osc(c, type, hz(m), now + i * 0.45, 0.45, 0.2, dest));
    return notes.length * 450;
  };
})();
