// Схемы подключения: голова, лицо, предплечье, грудь и контакты платы. Данные — из /api/guides, здесь только рисунок.
(function () {
  const E = EEG;
  const COL = { plus: '--c0', minus: '--c4', cn: '--c4', ref: '--c1' };
  const F = (E.fig = {});
  F.ROLE = { plus: 'Сигнал (+)', minus: 'Минус (−)', cn: 'Общий минус', ref: 'Опорный REF' };
  F.color = (e) => `var(${e.role === 'plus' && e.channel != null ? '--c' + [0, 2, 3, 5, 0, 2][e.channel] : COL[e.role]})`;

  const LINE = 'fill="none" stroke="var(--line-2)" stroke-width="1.6" stroke-linejoin="round" stroke-linecap="round"';
  const BODY = {
    head: `<circle cx="150" cy="150" r="106" ${LINE}/><path d="M134 46 L150 26 L166 46" ${LINE}/><path d="M43 134 c-12 -2 -14 34 1 34 M257 134 c12 -2 14 34 -1 34" ${LINE}/>
      <path d="M50 150H250M150 50V250" stroke="var(--grid)"/>`,
    face: `<path d="M150 30 C78 30 62 92 66 150 C70 212 112 268 150 268 C188 268 230 212 234 150 C238 92 222 30 150 30Z" ${LINE}/>
      <path d="M88 122 q22 -17 44 0 q-22 15 -44 0Z M168 122 q22 -17 44 0 q-22 15 -44 0Z M150 128 l-12 48 h20 M122 214 q28 15 56 0 M88 98 q22 -13 44 -3 M168 95 q22 -10 44 3" ${LINE}/><circle cx="110" cy="122" r="5" fill="var(--tx3)"/><circle cx="190" cy="122" r="5" fill="var(--tx3)"/>`,
    arm: `<path d="M8 118 C40 98 96 98 150 116 C196 130 214 130 232 132 L268 122 M232 132 L286 140 M8 186 C40 204 96 200 150 182 C196 170 214 170 232 172 L276 176 M268 122 q14 2 6 10 l-30 8 M286 140 q12 5 2 12 l-38 0 M284 156 q12 7 0 13 l-34 -3 M276 176 q10 -2 6 -8" ${LINE}/><path d="M20 126 q-10 24 0 52" ${LINE}/>`,
    chest: `<path d="M116 20 v30 C96 66 48 66 34 92 L28 262 M184 20 v30 C204 66 252 66 266 92 L272 262 M72 128 L78 262 M228 128 L222 262" ${LINE}/><path d="M150 84 V210 M112 72 q38 16 76 0" stroke="var(--grid)" fill="none"/>`,
  };
  const xy = (e) => { const p = e.xy || E.posXY[e.site] || [0, 0]; return e.fig === 'head' || !e.fig ? [150 + p[0] * 104, 150 - p[1] * 104] : [150 + p[0] * 130, 150 - p[1] * 130]; };
  F.body = (m, sel) => {
    const figs = [...new Set(m.electrodes.map((e) => e.fig))];
    return figs.map((f) => {
      const el = m.electrodes.map((e, i) => ({ ...e, i })).filter((e) => e.fig === f);
      const side = f === 'head' ? 'вид сверху, нос вверху' : f === 'arm' ? 'предплечье, локоть слева' : 'как в зеркале: левое слева';
      const solid = f === 'head' ? E.esc(JSON.stringify(Object.fromEntries(el.filter((e) => E.posXY[e.site]).map((e) => [e.site, F.color(e).slice(4, -1)])))) : '';
      return `<svg class="fig" ${solid ? `data-solid="${solid}"` : ''} viewBox="0 0 300 300" role="img" aria-label="Места электродов">${BODY[f]}${f === 'head' ? Object.entries(E.posXY).filter(([n]) => !/^A[12]$/.test(n) && !el.some((e) => e.site === n)).map(([, p]) => `<circle cx="${150 + p[0] * 104}" cy="${150 - p[1] * 104}" r="2.4" fill="var(--s3)" stroke="var(--line-2)"/>`).join('') : ''}
        ${el.map((e) => { const [x, y] = xy(e), up = y > 236 || e.site === 'Fpz', tight = f === 'head' && el.some((o) => { const [a, b] = xy(o); return o !== e && Math.abs(a - x) < 20 && Math.abs(b - y) < 40; }); return `<g class="fig-e ${sel === e.i ? 'on' : ''}" data-e="${e.i}"><circle cx="${x}" cy="${y}" r="17" class="halo" fill="${F.color(e)}"/><circle cx="${x}" cy="${y}" r="9" fill="${F.color(e)}"/><text x="${tight ? x + 30 : x}" y="${tight ? y + 5 : y + (up && e.site !== 'Fpz' ? 24 : f === 'head' && Math.abs(x - 150) > 90 ? 28 : 24)}" text-anchor="middle">${e.pin}</text></g>`; }).join('')}
        <text x="150" y="296" text-anchor="middle" class="cap">${side}</text></svg>`;
    }).join('');
  };
  // Как в документации VibZ+: вид на гнёзда спереди — справа REF, CN, затем A0…A5 влево; снизу платы 2×3 переключателя, CN — в сторону USB-C
  F.board = (m, sel) => {
    const top = ['REF', 'CN', ...[0, 1, 2, 3, 4, 5].map((i) => `A${i}P`)], bot = ['REF', 'CN', ...[0, 1, 2, 3, 4, 5].map((i) => `A${i}N`)];
    const X = (k) => 52 + (7 - k) * 45, used = {}; m.electrodes.forEach((e, i) => (used[e.pin] = { ...e, i }));
    const pin = (n, k, y, row) => { const e = (row || !/^(REF|CN)$/.test(n)) && used[n], on = e && sel === e.i; return `<g class="pin ${e ? 'use' : ''} ${on ? 'on' : ''}" ${e ? `data-e="${e.i}"` : ''}>
      ${e ? `<circle class="halo" cx="${X(k)}" cy="${y}" r="17" fill="${F.color(e)}"/>` : ''}<rect x="${X(k) - 9}" y="${y - 9}" width="18" height="18" rx="4" fill="${e ? F.color(e) : 'var(--s3)'}" stroke="var(--line-2)"/><text x="${X(k)}" y="${row ? y - 17 : y + 25}" text-anchor="middle">${n}</text></g>`; };
    const sw = [0, 1, 2, 3, 4, 5].map((c) => {
      const v = m.switches[String(c + 1)], x = 82 + (c % 3) * 123, y = 166 + Math.floor(c / 3) * 40;
      return `<g class="sw ${v ? 'use' : ''}"><rect x="${x - 20}" y="${y - 9}" width="40" height="18" rx="9" fill="var(--s3)" stroke="var(--line-2)"/>${v ? `<circle cx="${v === 'A' ? x - 11 : x + 11}" cy="${y}" r="7.5" fill="var(--tx)"/>` : ''}
        <text x="${x - 38}" y="${y + 4}" text-anchor="middle" class="${v === 'A' ? 'hit' : ''}">A${c}N</text><text x="${x + 34}" y="${y + 4}" text-anchor="middle" class="${v === 'CN' ? 'hit' : ''}">CN</text></g>`; }).join('');
    return `<svg class="fig board" viewBox="0 0 410 262" role="img" aria-label="Контакты платы"><rect x="22" y="14" width="368" height="112" rx="14" ${LINE}/>
      ${top.map((n, k) => pin(n, k, 58, true)).join('')}${bot.map((n, k) => pin(n, k, 88, false)).join('')}
      <text x="205" y="144" class="cap" text-anchor="middle">Переключатели снизу платы: слева гнёзда, справа USB-C</text>${sw}
      <text x="205" y="256" text-anchor="middle" class="cap">Схема, не чертёж: сверяйте с надписями на плате</text></svg>`;
  };
  // Наведение или нажатие на электрод подсвечивает его на теле, на плате и в списке
  F.link = (root) => {
    if (VZ.webgl()) $$('svg[data-solid]', root).forEach((svg) => { let h = null; const col = JSON.parse(svg.dataset.solid), box = document.createElement('div'), b = document.createElement('button'); box.className = 'fig-h'; b.className = 'lnk fig-3'; b.textContent = 'Показать на голове'; svg.replaceWith(box); box.append(svg, b); b.onclick = () => { if (h) { h.close(); h = null; } else { h = new VZ.Head3(box, { names: Object.keys(col), colors: Object.fromEntries(Object.entries(col).map(([n, c]) => [n, E.css(c)])), bar: false }); if (!h.ok) h = null; } box.classList.toggle('solid', !!h); b.textContent = h ? 'Показать схему' : 'Показать на голове'; }; });
    const pick = (i) => $$('[data-e]', root).forEach((g) => g.classList.toggle('on', i != null && g.dataset.e === String(i)));
    $$('[data-e]', root).forEach((g) => { g.onmouseenter = () => pick(g.dataset.e); g.onmouseleave = () => pick(null); g.onclick = () => pick(g.dataset.e); });
  };
})();
