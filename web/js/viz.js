// Универсальные визуализаторы результата (P2): ползунок, курсор и траектория, кнопки, текстовое поле, фигуры/цвета/геометрия,
// изображения и кандидаты, слуховые признаки, вероятности и отказ. Все компоненты принимают один вход:
//   { probs: {класс: p}, labels: {класс: подпись}, abstain: bool, top: класс|null, history: [...] }
// и рисуют ТОЛЬКО то, что дали. Демонстрация (demo) генерирует случайные вероятности и всегда помечается «ДЕМО · синтетика».
(function () {
  const E = EEG;
  const V = (E.viz = {});

  const bar = (labels, probs, top, abstain) => Object.entries(probs).sort((a, b) => b[1] - a[1]).map(([c, p]) =>
    `<div class="pbar"><span>${E.esc(labels[c] || c)}</span><div class="track"><i style="width:${(p * 100).toFixed(0)}%;${c === top && !abstain ? '' : 'opacity:.4'}"></i></div><span>${(p * 100).toFixed(0)}%</span></div>`).join('');

  const abst = (s) => (s.abstain ? `<div class="viz-abstain">${icon('lock')}<span>Отказ: уверенность ниже порога, действие не выбрано</span></div>` : '');

  // --- отдельные компоненты: каждый возвращает HTML (SVG), стили через переменные темы ---
  V.slider = (s) => {
    const up = s.probs.up || 0, dn = s.probs.down || 0, v = s.value ?? 0.5;
    const x = 10 + v * 280;
    return `<svg class="viz-svg" viewBox="0 0 300 70"><rect x="10" y="30" width="280" height="8" rx="4" fill="var(--s3)"/><rect x="10" y="30" width="${(x - 10).toFixed(0)}" height="8" rx="4" fill="var(--tx)"/>
      <circle cx="${x.toFixed(0)}" cy="34" r="11" fill="var(--bg)" stroke="var(--tx)" stroke-width="2.5"/>
      <text x="10" y="62" font-size="11" fill="var(--tx3)">меньше ${(dn * 100).toFixed(0)}%</text><text x="290" y="62" font-size="11" text-anchor="end" fill="var(--tx3)">больше ${(up * 100).toFixed(0)}%</text></svg>`;
  };
  V.cursor = (s) => {
    const dirs = { left: [-1, 0], right: [1, 0], up: [0, -1], down: [0, 1], feet: [0, 1], both: [0, -1] };
    const pts = s.trail || [[150, 100]];
    const [cx, cy] = pts[pts.length - 1];
    const path = pts.map((p, i) => (i ? 'L' : 'M') + p[0].toFixed(1) + ' ' + p[1].toFixed(1)).join(' ');
    const arrows = Object.entries(s.probs).map(([c, p]) => { const d = dirs[c]; if (!d) return ''; return `<path d="M150 100 l${d[0] * 80 * p} ${d[1] * 80 * p}" stroke="var(--c0)" stroke-width="3" stroke-linecap="round" opacity=".8"/>`; }).join('');
    return `<svg class="viz-svg" viewBox="0 0 300 200"><rect x="1" y="1" width="298" height="198" rx="10" fill="none" stroke="var(--line-2)"/><path d="M150 10V190M10 100H290" stroke="var(--grid)"/>
      ${arrows}<path d="${path}" fill="none" stroke="var(--tx2)" stroke-width="1.5"/><circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="7" fill="var(--tx)"/></svg>`;
  };
  V.buttons = (s) => `<div class="viz-btns">${Object.keys(s.probs).map((c) => `<div class="viz-btn ${c === s.top && !s.abstain ? 'on' : ''}">${E.esc(s.labels[c] || c)}<small>${(s.probs[c] * 100).toFixed(0)}%</small></div>`).join('')}</div>`;
  V.textfield = (s) => `<div class="viz-text"><div class="viz-text-field">${E.esc(s.text || '')}<i class="caret"></i></div><div class="mut">Кандидаты: ${Object.entries(s.probs).sort((a, b) => b[1] - a[1]).slice(0, 4).map(([c, p]) => `${E.esc(s.labels[c] || c)} ${(p * 100).toFixed(0)}%`).join(' · ')}</div></div>`;
  V.shapes = (s) => `<div class="viz-shapes">${Object.entries(s.probs).sort((a, b) => b[1] - a[1]).map(([c, p]) => `<div class="viz-shape ${c === s.top && !s.abstain ? 'on' : ''}" style="--p:${(p * 100).toFixed(0)}%">${E.glyph(c)}<span>${E.esc(s.labels[c] || c)}</span><small>${(p * 100).toFixed(0)}%</small></div>`).join('')}</div>`;
  V.candidates = (s) => `<div class="viz-cands">${Object.entries(s.probs).sort((a, b) => b[1] - a[1]).slice(0, 6).map(([c, p], i) => `<div class="viz-cand ${i === 0 && !s.abstain ? 'on' : ''}"><div class="viz-cand-img">${E.glyph(c)}</div><span>${E.esc(s.labels[c] || c)}</span><small>${(p * 100).toFixed(0)}%</small></div>`).join('')}</div>`;
  V.audio = (s) => {
    const ks = Object.keys(s.probs), n = ks.length || 1;
    const bars = ks.map((c, i) => { const h = 4 + s.probs[c] * 70; return `<rect x="${10 + i * (280 / n)}" y="${80 - h}" width="${Math.max(6, 280 / n - 8)}" height="${h.toFixed(0)}" rx="3" fill="var(--c4)" opacity="${c === s.top && !s.abstain ? 1 : .45}"/><text x="${10 + i * (280 / n) + 4}" y="94" font-size="9" fill="var(--tx3)">${E.esc((s.labels[c] || c).slice(0, 8))}</text>`; }).join('');
    return `<svg class="viz-svg" viewBox="0 0 300 100">${bars}</svg>`;
  };
  V.probs = (s) => `<div class="ctl-bars">${bar(s.labels, s.probs, s.top, s.abstain)}</div>`;

  // единая сборка: выбранный компонент + полоса вероятностей + отказ
  V.render = (kind, s) => {
    const body = (V[kind] || V.probs)(s);
    const extra = kind === 'probs' ? '' : `<div class="viz-probs">${bar(s.labels, s.probs, s.top, s.abstain)}</div>`;
    return `<div class="viz-wrap">${s.demo ? `<div class="viz-demo">Пример на случайных числах</div>` : ''}${body}${extra}${abst(s)}</div>`;
  };

  // --- демонстрация: случайные вероятности (НЕ из EEG) ---
  V.demoState = (kind, classes, labels, t, seed, thr) => {
    const rnd = CH.rng(CH.hash(seed + ':' + Math.floor(t)));
    const raw = classes.map(() => rnd() ** 2 + 0.05), sum = raw.reduce((a, b) => a + b, 0);
    const probs = Object.fromEntries(classes.map((c, i) => [c, raw[i] / sum]));
    const top = classes.reduce((a, b) => (probs[a] >= probs[b] ? a : b));
    const trail = [[150, 100]];
    for (let i = 1; i <= 24; i++) { const a = (t * 0.4 + i * 0.26); trail.push([150 + Math.cos(a) * i * 4.5, 100 + Math.sin(a * 1.3) * i * 3.2]); }
    return { probs, labels, top, abstain: probs[top] < thr, demo: true, trail, value: 0.5 + 0.4 * Math.sin(t * 0.5), text: 'демо' };
  };
})();
