// Рисованные образы для подсказок и результатов: фигуры, цвета, предметы. Только статичные контуры, без мерцания.
(function () {
  const COLORS = { red: '#e5484d', green: '#30a46c', blue: '#3e63dd', yellow: '#f5c518' };
  const P = {
    circle: '<circle cx="50" cy="50" r="34"/>',
    square: '<rect x="17" y="17" width="66" height="66" rx="3"/>',
    triangle: '<path d="M50 14 L88 82 H12 Z" stroke-linejoin="round"/>',
    line: '<path d="M18 82 L82 18"/>',
    hline: '<path d="M10 50 H90"/>',
    vline: '<path d="M50 10 V90"/>',
    apple: '<path d="M50 32c-20-9-36 7-32 27 4 20 20 30 32 25 12 5 28-5 32-25 4-20-12-36-32-27z" stroke-linejoin="round"/><path d="M50 32c0-9 4-15 10-19"/><path d="M56 20c8-8 18-6 20-2-6 7-14 7-20 2z" stroke-linejoin="round"/>',
    cup: '<path d="M20 32H68V60c0 14-10 22-24 22S20 74 20 60z" stroke-linejoin="round"/><path d="M68 40h6c10 0 10 20 0 20h-6"/><path d="M14 90H74"/>',
    ball: '<circle cx="50" cy="50" r="34"/><path d="M16 50H84M50 16C36 34 36 66 50 84M50 16c14 18 14 50 0 68"/>',
    key: '<circle cx="27" cy="50" r="15"/><path d="M42 50H90M72 50v13M83 50v11"/>',
    static: '<path d="M50 18 L82 76 H18 Z" stroke-linejoin="round"/>',
    rotating: '<path d="M50 30 L69 64 H31 Z" stroke-linejoin="round"/><path d="M50 8a42 42 0 0 1 42 42"/><path d="M92 50l-8-8M92 50l8-8"/><path d="M50 92A42 42 0 0 1 8 50"/><path d="M8 50l8 8M8 50l-8 8"/>',
  };
  EEG.glyph = (id, cls = '') => {
    if (EEG.isSpec && EEG.isSpec(id)) return EEG.stim(id);
    const col = COLORS[id];
    const body = col ? `<circle cx="50" cy="50" r="38" fill="${col}" stroke="none"/>` : (P[id] || '<circle cx="50" cy="50" r="6" fill="currentColor" stroke="none"/>');
    return `<svg class="glyph ${cls}" viewBox="0 0 100 100" aria-hidden="true">${body}</svg>`;
  };
  EEG.glyphOf = (cls) => (cls && (cls.glyph || cls.id)) || '';
})();
