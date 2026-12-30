// Объёмная голова: своя сетка (без чужих моделей), электроды 10–20, значения в измеренных точках, заливка только рядом с ними и дуги между каналами.
// Сигнал берётся с поверхности: глубина мозга здесь не показывается и не восстанавливается. Рисуется по требованию (поворот, новые данные), постоянного цикла кадров нет.
// Все головы страницы рисует один скрытый холст WebGL, результат копируется в обычный холст: так снимок PNG и тема работают как у остальных графиков.
(function () {
  const V = window.VZ, C0 = [0, -.02, .1], NEAR = .42;  // центр черепа; дальше NEAR от электрода заливки нет

  // ---------- форма: гладкое объединение простых тел, расстояние до поверхности ----------
  const len = Math.hypot, smin = (a, b, k) => { const h = Math.max(k - Math.abs(a - b), 0) / k; return Math.min(a, b) - h * h * k * .25; };
  const ell = (x, y, z, cx, cy, cz, a, b, c) => { const X = (x - cx) / a, Y = (y - cy) / b, Z = (z - cz) / c, k0 = len(X, Y, Z), k1 = len(X / a, Y / b, Z / c); return k0 < 1e-6 ? -Math.min(a, b, c) : k0 * (k0 - 1) / k1; };
  const cap = (x, y, z, ax, ay, az, bx, by, bz, ra, rb) => { const px = x - ax, py = y - ay, pz = z - az, dx = bx - ax, dy = by - ay, dz = bz - az, t = Math.max(0, Math.min(1, (px * dx + py * dy + pz * dz) / (dx * dx + dy * dy + dz * dz))); return len(px - dx * t, py - dy * t, pz - dz * t) - ra - (rb - ra) * t; };
  const shape = (V.headSdf = (x0, y, z) => {
    const x = Math.abs(x0);  // левая и правая половины одинаковы
    let d = ell(x, y, z, 0, -.06, .1, .755, .94, .8);                        // череп
    d = smin(d, ell(x, y, z, 0, .36, -.42, .55, .5, .62), .3);                // лицо
    d = smin(d, ell(x, y, z, 0, .5, -.86, .33, .33, .24), .26);               // челюсть
    d = smin(d, ell(x, y, z, 0, .74, -.97, .13, .11, .1), .16);               // подбородок
    d = smin(d, ell(x, y, z, .3, .64, -.42, .17, .15, .13), .2);              // скулы
    d = smin(d, cap(x, y, z, 0, .86, -.12, .2, .8, -.08, .05, .04), .14);     // надбровье
    d = -smin(-d, ell(x, y, z, .235, .955, -.24, .13, .12, .085), .14);       // глазницы
    d = smin(d, ell(x, y, z, .225, .775, -.255, .1, .1, .075), .05);          // веки
    d = smin(d, cap(x, y, z, 0, .87, -.2, 0, 1.03, -.5, .035, .062), .1);     // спинка носа
    d = smin(d, ell(x, y, z, .06, .945, -.525, .055, .07, .045), .06);        // крылья носа
    d = smin(d, ell(x, y, z, 0, .845, -.7, .15, .07, .035), .05);             // верхняя губа
    d = smin(d, ell(x, y, z, 0, .835, -.765, .12, .065, .04), .035);          // нижняя губа
    d = smin(d, cap(x, y, z, 0, -.2, -.5, 0, -.3, -1.75, .43, .4), .22);      // шея
    d = smin(d, ell(x, y, z, 0, -.32, -1.95, 1.05, .5, .34), .32);            // плечи
    // ухо: тонкая наклонная пластина с углублением
    const c = Math.cos(.28), s = Math.sin(.28), ey = (y + .1) * c - (z + .33) * s, ez = (y + .1) * s + (z + .33) * c, ex = x - .79 - ey * -.28; let e = ell(ex, ey, ez, 0, 0, 0, .062, .125, .2);
    e = -smin(-e, ell(ex, ey, ez, .062, .018, .015, .045, .068, .115), .03); return smin(d, e, .05);
  });
  const grad = (x, y, z) => { const e = .004, a = shape(x + e, y, z) - shape(x - e, y, z), b = shape(x, y + e, z) - shape(x, y - e, z), c = shape(x, y, z + e) - shape(x, y, z - e), l = len(a, b, c) || 1; return [a / l, b / l, c / l]; };

  // Сетка методом «surface nets»: одна вершина на ячейку, через которую проходит поверхность
  V.headMesh = (st = .036) => {
    const lo = [-.98, -1.1, -1.74], n = [Math.ceil(1.96 / st) + 1, Math.ceil(2.28 / st) + 1, Math.ceil(2.72 / st) + 1], [nx, ny, nz] = n, D = new Float32Array(nx * ny * nz), id = (i, j, k) => i + nx * (j + ny * k);
    // Далёкие от поверхности кубики B×B×B пропускаются по одной пробе в центре: без этого сетка считалась бы вдесятеро дольше
    const B = 4, f = (i, j, k) => shape(lo[0] + i * st, lo[1] + j * st, lo[2] + k * st);
    for (let k = 0; k < nz; k += B) for (let j = 0; j < ny; j += B) for (let i = 0; i < nx; i += B) { const c = f(i + 1.5, j + 1.5, k + 1.5), far = Math.abs(c) > st * 6; for (let z = k; z < Math.min(nz, k + B); z++) for (let y = j; y < Math.min(ny, j + B); y++) for (let x = i; x < Math.min(nx, i + B); x++) D[id(x, y, z)] = far ? c : f(x, y, z); }
    const at = new Int32Array(D.length).fill(-1), P = [], N = [], I = [];
    for (let k = 0; k < nz - 1; k++) for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
      let m = 0; const v = []; for (let q = 0; q < 8; q++) { const d = D[id(i + (q & 1), j + ((q >> 1) & 1), k + (q >> 2))]; v.push(d); if (d < 0) m |= 1 << q; } if (!m || m === 255) continue;
      let sx = 0, sy = 0, sz = 0, c = 0; for (let a = 0; a < 8; a++) for (const b of [1, 2, 4]) { if (a & b) continue; const e = a | b; if ((v[a] < 0) === (v[e] < 0)) continue; const t = v[a] / (v[a] - v[e]); sx += (a & 1) + (b === 1 ? t : 0); sy += ((a >> 1) & 1) + (b === 2 ? t : 0); sz += (a >> 2) + (b === 4 ? t : 0); c++; }
      let x = lo[0] + (i + sx / c) * st, y = lo[1] + (j + sy / c) * st, z = lo[2] + (k + sz / c) * st, g = [v[1] + v[3] + v[5] + v[7] - v[0] - v[2] - v[4] - v[6], v[2] + v[3] + v[6] + v[7] - v[0] - v[1] - v[4] - v[5], v[4] + v[5] + v[6] + v[7] - v[0] - v[1] - v[2] - v[3]]; const gl = len(...g) || 1, d = shape(x, y, z) / gl; x -= g[0] * d; y -= g[1] * d; z -= g[2] * d; g = grad(x, y, z);
      at[id(i, j, k)] = P.length / 3; P.push(x, y, z); N.push(...g);
    }
    const quad = (a, b, c, d, f) => { if (a < 0 || b < 0 || c < 0 || d < 0) return; f ? I.push(a, b, c, a, c, d) : I.push(a, c, b, a, d, c); };
    for (let k = 1; k < nz - 1; k++) for (let j = 1; j < ny - 1; j++) for (let i = 1; i < nx - 1; i++) { const o = D[id(i, j, k)] < 0;
      if (o !== D[id(i + 1, j, k)] < 0) quad(at[id(i, j - 1, k - 1)], at[id(i, j, k - 1)], at[id(i, j, k)], at[id(i, j - 1, k)], o);
      if (o !== D[id(i, j + 1, k)] < 0) quad(at[id(i - 1, j, k - 1)], at[id(i - 1, j, k)], at[id(i, j, k)], at[id(i, j, k - 1)], o);
      if (o !== D[id(i, j, k + 1)] < 0) quad(at[id(i - 1, j - 1, k)], at[id(i, j - 1, k)], at[id(i, j, k)], at[id(i - 1, j, k)], o); }
    return { p: new Float32Array(P), n: new Float32Array(N), i: new Uint16Array(I), nv: P.length / 3 };
  };
  // Место электрода: точка схемы 10–20 (вид сверху) → угол от макушки → поверхность головы. Наклон 90° — линия Fpz–T7–Oz.
  V.headAt = ([x, y]) => {
    const r = len(x, y), th = r * Math.PI / 1.8, az = Math.atan2(y, x), d = [Math.sin(th) * Math.cos(az), Math.sin(th) * Math.sin(az), Math.cos(th)]; let t = 1.6;
    for (let k = 0; k < 40; k++) { const s = shape(C0[0] + d[0] * t, C0[1] + d[1] * t, C0[2] + d[2] * t); t -= s * .8; if (Math.abs(s) < 1e-4) break; }
    const p = [0, 1, 2].map((i) => C0[i] + d[i] * t); return { p, n: grad(...p) };
  };
  // Дуга над поверхностью между двумя точками; чем дальше точки, тем она выше
  V.headArc = (a, b, n = 28) => { const m = [0, 1, 2].map((i) => (a[i] + b[i]) / 2 - C0[i]), l = len(...m) || 1, d = len(a[0] - b[0], a[1] - b[1], a[2] - b[2]), top = .92 + .24 * d, q = m.map((v, i) => C0[i] + (l < .15 ? [0, 0, 1][i] : v / l) * top); return [...Array(n + 1)].map((_, k) => { const t = k / n, u = 1 - t; return [0, 1, 2].map((i) => u * u * a[i] + 2 * u * t * (2 * q[i] - (a[i] + b[i]) / 2) + t * t * b[i]); }); };
  // Значение в точке поверхности: среднее соседних электродов по близости и прозрачность, которая сходит на нет к NEAR
  V.headField = (els, p) => { let s = 0, w = 0, d0 = 9; for (const e of els) { const d = len(e.p[0] - p[0], e.p[1] - p[1], e.p[2] - p[2]), q = Math.exp(-((d / .2) ** 2)); s += q * e.v; w += q; if (d < d0) d0 = d; } const u = Math.max(0, Math.min(1, (NEAR - d0) / (NEAR * .55))); return { v: w > 1e-12 ? s / w : 0, a: u * u * (3 - 2 * u) }; };

  // ---------- матрицы ----------
  const mul = (a, b) => { const o = new Float32Array(16); for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k]; return o; };
  V.headCam = (yaw, pitch, dist, asp, to = [0, 0, -.16]) => {
    const cp = Math.cos(pitch), e = [Math.sin(yaw) * cp * dist + to[0], Math.cos(yaw) * cp * dist + to[1], Math.sin(pitch) * dist + to[2]], f = to.map((v, i) => (v - e[i]) / dist), r = [-Math.cos(yaw), Math.sin(yaw), 0], u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]], dt = (a) => -(a[0] * e[0] + a[1] * e[1] + a[2] * e[2]);
    const view = new Float32Array([r[0], u[0], -f[0], 0, r[1], u[1], -f[1], 0, r[2], u[2], -f[2], 0, dt(r), dt(u), -dt(f), 1]), fv = 1 / Math.tan(.24), z0 = Math.max(.1, dist - 3.2), z1 = dist + 3.2, pr = new Float32Array([fv / asp, 0, 0, 0, 0, fv, 0, 0, 0, 0, -(z1 + z0) / (z1 - z0), -1, 0, 0, (-2 * z1 * z0) / (z1 - z0), 0]);
    return { eye: e, m: mul(pr, view), r, u, f };
  };
  V.headProject = (cam, p, w, h) => { const m = cam.m, x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12], y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13], q = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15]; return [(x / q + 1) * w / 2, (1 - y / q) * h / 2]; };
  if (typeof document === 'undefined') return;

  // ---------- общий WebGL ----------
  const E = EEG;
  let G = null;
  const VS = 'attribute vec3 p,n;attribute vec4 c;uniform mat4 M;uniform vec3 O,S,X,Y,Z;varying vec3 N,W;varying vec4 K;void main(){vec3 q=p*S;vec3 w=O+X*q.x+Y*q.y+Z*q.z;vec3 k=n/S;N=X*k.x+Y*k.y+Z*k.z;W=w;K=c;gl_Position=M*vec4(w,1.);}';
  const FS = 'precision mediump float;varying vec3 N,W;varying vec4 K;uniform vec3 B,E,L;uniform vec4 U;uniform float F;void main(){vec3 n=normalize(N),v=normalize(E-W);vec3 b=mix(B,U.rgb,U.a);b=mix(b,K.rgb,K.a);float d=max(dot(n,L),0.),h=.5+.5*n.z,r=1.-max(dot(n,v),0.);vec3 c=b*(.44+.2*h+.46*d)*(1.-.34*r*r);float a=1.;if(F>0.)a=smoothstep(-1.72,-1.2,W.z);gl_FragColor=vec4(c*a,a);}';
  const gl0 = () => {
    if (G) return G.lost ? null : G; const cv = document.createElement('canvas'), gl = cv.getContext('webgl', { antialias: true, alpha: true, premultipliedAlpha: true, powerPreference: 'low-power' }); if (!gl) { G = { lost: true }; return null; }
    const sh = (t, s) => { const x = gl.createShader(t); gl.shaderSource(x, s); gl.compileShader(x); return x; }, pr = gl.createProgram(); gl.attachShader(pr, sh(gl.VERTEX_SHADER, VS)); gl.attachShader(pr, sh(gl.FRAGMENT_SHADER, FS)); ['p', 'n', 'c'].forEach((a, i) => gl.bindAttribLocation(pr, i, a)); gl.linkProgram(pr);
    if (!gl.getProgramParameter(pr, gl.LINK_STATUS)) { G = { lost: true }; return null; }
    const u = {}; ['M', 'O', 'S', 'X', 'Y', 'Z', 'B', 'E', 'L', 'U', 'F'].forEach((k) => (u[k] = gl.getUniformLocation(pr, k))); const buf = (t, d, m = gl.STATIC_DRAW) => { const b = gl.createBuffer(); gl.bindBuffer(t, b); gl.bufferData(t, d, m); return b; };
    const geo = (p, n, i) => ({ p: buf(gl.ARRAY_BUFFER, p), n: buf(gl.ARRAY_BUFFER, n), i: buf(gl.ELEMENT_ARRAY_BUFFER, i), k: i.length }), H = V.headMesh(), S = ball(); cv.addEventListener('webglcontextlost', () => { G.lost = true; });
    return (G = { cv, gl, pr, u, buf, geo, head: geo(H.p, H.n, H.i), H, ball: geo(S.p, S.p, S.i) });
  };
  const ball = (a = 20, b = 12) => { const p = [], i = []; for (let j = 0; j <= b; j++) for (let k = 0; k <= a; k++) { const t = (j / b) * Math.PI, f = (k / a) * 2 * Math.PI; p.push(Math.sin(t) * Math.cos(f), Math.sin(t) * Math.sin(f), Math.cos(t)); } for (let j = 0; j < b; j++) for (let k = 0; k < a; k++) { const q = j * (a + 1) + k; i.push(q, q + a + 1, q + 1, q + 1, q + a + 1, q + a + 2); } return { p: new Float32Array(p), i: new Uint16Array(i) }; };
  const tube = (pts, r, m = 8) => { const p = [], n = [], i = []; pts.forEach((c, k) => { const a = pts[Math.max(0, k - 1)], b = pts[Math.min(pts.length - 1, k + 1)], t = b.map((v, q) => v - a[q]), l = len(...t), T = t.map((v) => v / l), o = c.map((v, q) => v - C0[q]), s = [T[1] * o[2] - T[2] * o[1], T[2] * o[0] - T[0] * o[2], T[0] * o[1] - T[1] * o[0]], sl = len(...s) || 1, S = s.map((v) => v / sl), U = [S[1] * T[2] - S[2] * T[1], S[2] * T[0] - S[0] * T[2], S[0] * T[1] - S[1] * T[0]]; for (let q = 0; q < m; q++) { const f = (q / m) * 2 * Math.PI, d = S.map((v, z) => v * Math.cos(f) + U[z] * Math.sin(f)); n.push(...d); p.push(...c.map((v, z) => v + d[z] * r)); } if (k) for (let q = 0; q < m; q++) { const A = (k - 1) * m, B = k * m, z = (q + 1) % m; i.push(A + q, B + q, A + z, A + z, B + q, B + z); } }); return { p: new Float32Array(p), n: new Float32Array(n), i: new Uint16Array(i) }; };
  const rgb = (h) => (h[0] === '#' ? [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16) / 255) : (h.match(/\d+/g) || [128, 128, 128]).slice(0, 3).map((v) => v / 255));

  const NEARV = 6.5, VIEWS = [['Спереди', 0, .12], ['Слева', -Math.PI / 2, .12], ['Сверху', Math.PI, 1.5], ['Сзади', Math.PI, .12], ['Справа', Math.PI / 2, .12]], all = new Set();
  /* o: { values {электрод: число}, names [измеренные], colors {электрод: цвет}, unit, div, lim [lo, hi], fill, arcs [{a, b, v, w 0..1, color}], sel, onPick(имя), tip(имя), views } */
  class Head3 {
    constructor(host, o = {}) {
      this.ok = !!gl0(); this.host = host; if (!this.ok) return; this.o = o; this.dist = NEARV; all.add(this);
      const el = (this.el = document.createElement('div')); el.className = 'h3'; el.innerHTML = `<canvas tabindex="0" role="img" aria-label="Объёмная голова с электродами. Стрелки поворачивают, плюс и минус меняют размер"></canvas>${o.views === false ? '' : `<div class="seg sm h3-v" role="group" aria-label="Вид">${VIEWS.map(([t], i) => `<button data-i="${i}">${t}</button>`).join('')}</div>`}`; host.appendChild(el); const cv = (this.cv = $('canvas', el));
      $$('[data-i]', el).forEach((b) => (b.onclick = () => this.go(VIEWS[b.dataset.i][1], VIEWS[b.dataset.i][2])));
      let d = null; const px = (e) => { const r = cv.getBoundingClientRect(), k = cv.width / r.width; return [(e.clientX - r.left) * k, (e.clientY - r.top) * k]; };
      cv.addEventListener('pointerdown', (e) => { if (e.button) return; cv.setPointerCapture(e.pointerId); d = { x: e.clientX, y: e.clientY, yaw: this.yaw, pitch: this.pitch, moved: false }; cancelAnimationFrame(this._go); });
      cv.addEventListener('pointermove', (e) => { if (d) { const dx = e.clientX - d.x, dy = e.clientY - d.y; if (!(d.moved ||= len(dx, dy) > 4)) return; this.yaw = d.yaw + dx * .009; this.pitch = Math.max(-.35, Math.min(1.5, d.pitch + dy * .009)); V.tip(''); cv.classList.add('drag'); return this.redraw(); } const q = this.near(...px(e)); cv.style.cursor = q && this.o.onPick ? 'pointer' : ''; V.tip(q ? this.text(q) : '', e.clientX, e.clientY); });
      cv.addEventListener('pointerup', (e) => { if (d && !d.moved && this.o.onPick) { const q = this.near(...px(e)); if (q) this.o.onPick(q); } d = null; cv.classList.remove('drag'); }); cv.addEventListener('pointercancel', () => { d = null; cv.classList.remove('drag'); }); cv.addEventListener('pointerleave', () => V.tip(''));
      cv.addEventListener('wheel', (e) => { if (e.ctrlKey || (document.activeElement !== cv && !this.o.wheel)) return; e.preventDefault(); this.size(e.deltaY > 0 ? 1.1 : .91); }, { passive: false }); cv.addEventListener('dblclick', () => this.home());
      cv.addEventListener('keydown', (e) => { const f = { ArrowLeft: () => (this.yaw -= .15), ArrowRight: () => (this.yaw += .15), ArrowUp: () => (this.pitch = Math.min(1.5, this.pitch + .12)), ArrowDown: () => (this.pitch = Math.max(-.35, this.pitch - .12)), '+': () => this.size(.9), '=': () => this.size(.9), '-': () => this.size(1.1), 0: () => this.home() }[e.key]; if (f && !e.ctrlKey && !e.altKey) { e.preventDefault(); f(); this.redraw(); } });
      this.ro = new ResizeObserver(() => this.redraw()); this.ro.observe(el); this.set(o);
    }
    // Исходный вид: три четверти с той стороны, где стоят измеряемые электроды
    home(now) { let x = 0, y = 0; this.names.forEach((n) => { x += this.places[n].n[0]; y += this.places[n].n[1]; }); const k = this.names.length || 1, back = y / k < -.12, yaw = back ? Math.PI - .55 : Math.abs(x / k) > .5 ? Math.sign(x) * 1.1 : .55, pitch = .55; this.dist = NEARV; if (now) { this.yaw = yaw; this.pitch = pitch; } else this.go(yaw, pitch); }
    size(k) { this.dist = Math.max(4.2, Math.min(12, this.dist * k)); this.redraw(); }
    go(yaw, pitch) {
      cancelAnimationFrame(this._go); const y0 = this.yaw, p0 = this.pitch, dy = ((yaw - y0 + Math.PI) % (2 * Math.PI) + 2 * Math.PI) % (2 * Math.PI) - Math.PI, t0 = performance.now(), ms = matchMedia('(prefers-reduced-motion: reduce)').matches || document.documentElement.classList.contains('still') ? 0 : 320;
      const step = (t) => { const u = ms ? Math.min(1, Math.max(0, (t - t0) / ms)) : 1, k = 1 - (1 - u) ** 3; this.yaw = y0 + dy * k; this.pitch = p0 + (pitch - p0) * k; this.paint(); if (u < 1 && !document.hidden) this._go = requestAnimationFrame(step); }; step(t0);
    }
    set(o) {
      Object.assign(this.o, o); const q = this.o, P = E.posXY; if (!P) { E.findProtocol().then(() => this.set({})); return; }
      this.places ||= Object.fromEntries(Object.entries(P).map(([k, v]) => [k, V.headAt(v)]));
      const names = (q.names || Object.keys(q.values || {})).filter((n) => this.places[n]), vals = q.values || {}, v = names.map((n) => vals[n]).filter((z) => z != null && isFinite(z)); this.names = names; if (this.yaw == null && names.length) this.home(true); this.div = q.div ?? v.some((z) => z < 0);
      const m = Math.max(...v.map(Math.abs), 1e-9); this.lim = q.lim || (this.div ? [-m, m] : [Math.min(...v), Math.max(...v)]); if (!(this.lim[1] > this.lim[0])) this.lim = [this.lim[0], this.lim[0] + 1]; this.col = null; this.redraw();
    }
    unit(v) { const u = (v - this.lim[0]) / (this.lim[1] - this.lim[0]); return this.div ? u : .12 + .76 * u; }
    lut() { return this.div ? V.divLut() : V.theme().lut; }
    has(n) { const v = (this.o.values || {})[n]; return v != null && isFinite(v); }
    text(n) { return this.o.tip ? this.o.tip(n) : `<b>${E.esc(n)}</b>${this.has(n) ? ` ${V.nf(this.o.values[n])} ${E.esc(this.o.unit || '')}` : this.names.includes(n) ? '' : ' не измеряется'}`; }
    near(x, y) { let b = null, d = (20 * CH.s(1)) ** 2; (this.hit || []).forEach(([a, c, n, w]) => { const e = ((a - x) ** 2 + (c - y) ** 2) / w; if (e < d) { d = e; b = n; } }); return b; }
    redraw() { if (this._r) return; this._r = requestAnimationFrame(() => { this._r = 0; this.paint(); }); }
    paint() {
      const cv = this.cv, g0 = gl0(); if (!this.places || this.yaw == null || !cv.isConnected || !cv.clientWidth || document.hidden || !g0) return; const { g, w, h, dpr } = CH.fit(cv), T = V.theme(), { gl, u, buf } = g0, lut = this.lut(), o = this.o;
      if (g0.cv.width !== w || g0.cv.height !== h) { g0.cv.width = w; g0.cv.height = h; }
      const cam = (this.cam = V.headCam(this.yaw, this.pitch, this.dist * Math.max(1, .92 * h / w), w / h)); gl.viewport(0, 0, w, h); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT); gl.enable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.useProgram(g0.pr);
      const key = [.55, -.35, .76], L = [0, 1, 2].map((i) => cam.r[i] * -key[1] * .9 + cam.u[i] * key[2] - cam.f[i] * key[0]), ll = len(...L); gl.uniformMatrix4fv(u.M, false, cam.m); gl.uniform3fv(u.E, cam.eye); gl.uniform3fv(u.L, L.map((v) => v / ll));
      const draw = (q, c, B, at = [0, 0, 0], S = [1, 1, 1], X = [1, 0, 0], Y = [0, 1, 0], Z = [0, 0, 1], F = 0) => { [[q.p, 0, 3], [q.n, 1, 3]].forEach(([b, i, n]) => { gl.bindBuffer(gl.ARRAY_BUFFER, b); gl.enableVertexAttribArray(i); gl.vertexAttribPointer(i, n, gl.FLOAT, false, 0, 0); }); if (c) { gl.bindBuffer(gl.ARRAY_BUFFER, c); gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 4, gl.UNSIGNED_BYTE, true, 0, 0); } else { gl.disableVertexAttribArray(2); gl.vertexAttrib4f(2, 0, 0, 0, 0); } gl.uniform3fv(u.B, B); gl.uniform4f(u.U, 0, 0, 0, 0); gl.uniform3fv(u.O, at); gl.uniform3fv(u.S, S); gl.uniform3fv(u.X, X); gl.uniform3fv(u.Y, Y); gl.uniform3fv(u.Z, Z); gl.uniform1f(u.F, F); gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, q.i); gl.drawElements(gl.TRIANGLES, q.k, gl.UNSIGNED_SHORT, 0); };
      if (o.fill && (!this.col || this.colT !== T)) {
        const els = this.names.filter((n) => this.has(n)).map((n) => ({ p: this.places[n].p, v: o.values[n] })), H = g0.H, c = new Uint8Array(H.nv * 4); if (els.length) for (let k = 0; k < H.nv; k++) { const f = V.headField(els, [H.p[3 * k], H.p[3 * k + 1], H.p[3 * k + 2]]); if (!f.a) continue; const i = Math.round(Math.max(0, Math.min(1, this.unit(f.v))) * 255) * 3; c[4 * k] = lut[i]; c[4 * k + 1] = lut[i + 1]; c[4 * k + 2] = lut[i + 2]; c[4 * k + 3] = 235 * f.a; }
        if (this.col0) gl.deleteBuffer(this.col0); this.col = this.col0 = buf(gl.ARRAY_BUFFER, c); this.colT = T;
      }
      draw(g0.head, o.fill ? this.col : null, T.dark ? [.40, .425, .46] : [.93, .925, .9], undefined, undefined, undefined, undefined, undefined, 1);
      const disc = (n, r, c) => { const { p, n: z } = this.places[n], a = Math.abs(z[2]) > .9 ? [1, 0, 0] : [0, 0, 1], x = [a[1] * z[2] - a[2] * z[1], a[2] * z[0] - a[0] * z[2], a[0] * z[1] - a[1] * z[0]], l = len(...x), X = x.map((v) => v / l), Y = [z[1] * X[2] - z[2] * X[1], z[2] * X[0] - z[0] * X[2], z[0] * X[1] - z[1] * X[0]]; draw(g0.ball, null, c, p, [r, r, r * .42], X, Y, z); }, tone = (n) => (this.has(n) ? (() => { const i = Math.round(Math.max(0, Math.min(1, this.unit(o.values[n]))) * 255) * 3; return [lut[i] / 255, lut[i + 1] / 255, lut[i + 2] / 255]; })() : rgb((o.colors || {})[n] || T.ch[0]));
      if (o.free !== false) for (const n of Object.keys(this.places)) if (!this.names.includes(n) && !/^A[12]$/.test(n)) disc(n, .026, T.dark ? [.62, .65, .69] : [.6, .61, .6]);
      this.names.forEach((n) => { if (n === o.sel) disc(n, .098, rgb(T.tx)); else disc(n, .084, rgb(T.dark ? '#0e1013' : '#ffffff')); const { p, n: z } = this.places[n]; const c = tone(n); const keep = this.places[n]; this.places[n] = { p: p.map((v, i) => v + z[i] * .016), n: z }; disc(n, .07, c); this.places[n] = keep; });
      (o.arcs || []).forEach((a) => { const A = this.places[a.a], B = this.places[a.b]; if (!A || !B) return; const t = tube(V.headArc(A.p, B.p), .007 + .014 * (a.w ?? .5)), q = g0.geo(t.p, t.n, t.i), c = a.color ? rgb(a.color) : rgb(V.color(lut, a.u ?? .6)); draw(q, null, c); [q.p, q.n, q.i].forEach((b) => gl.deleteBuffer(b)); });
      g.clearRect(0, 0, w, h); g.drawImage(g0.cv, 0, 0);
      // подписи поверх: только обращённые к зрителю электроды
      this.hit = []; const face = (n) => { const { p, n: z } = this.places[n], d = cam.eye.map((v, i) => v - p[i]), l = len(...d); return (z[0] * d[0] + z[1] * d[1] + z[2] * d[2]) / l; };
      for (const n of Object.keys(this.places)) { const m = this.names.includes(n), f = face(n); if (f < .06 || (!m && o.free === false)) continue; const { p, n: z } = this.places[n], [x, y] = V.headProject(cam, p, w, h); this.hit.push([x, y, n, m ? 1 : .35]); if (!m) continue; const [x1, y1] = V.headProject(cam, p.map((v, i) => v + cam.u[i] * .19), w, h), s = o.texts && o.texts[n] ? o.texts[n] : this.has(n) && o.show !== false ? `${n}  ${V.nf(o.values[n], Math.abs(o.values[n]) < 10 ? 1 : 0)}` : n;
        g.globalAlpha = Math.min(1, (f - .06) * 6); V.font(g, dpr, 11.5, 600); g.textAlign = 'center'; g.textBaseline = 'middle'; const W = g.measureText(s).width + 10 * dpr; g.fillStyle = T.s1; g.globalAlpha *= .86; g.beginPath(); g.roundRect(x1 - W / 2, y1 - 8.5 * dpr, W, 17 * dpr, 5 * dpr); g.fill(); g.globalAlpha = Math.min(1, (f - .06) * 6); g.fillStyle = T.tx; g.fillText(s, x1, y1 + .5 * dpr); g.globalAlpha = 1; }
      if (v0(this)) V.scaleBar(g, dpr, w - 58 * dpr, h * .24, h * .42, lut, [[this.div ? 1 : .88, V.nf(this.lim[1], 1) + ' ' + (o.unit || '')], ...(this.div ? [[.5, '0']] : []), [this.div ? 0 : .12, V.nf(this.lim[0], 1)]]);
    }
    close() { all.delete(this); cancelAnimationFrame(this._go); if (this.ro) this.ro.disconnect(); if (this.col0 && G && G.gl) G.gl.deleteBuffer(this.col0); if (this.el) this.el.remove(); }
  }
  const v0 = (q) => q.o.bar !== false && q.names.some((n) => q.has(n));
  V.Head3 = Head3; V.head3ok = () => !!gl0(); let can = null;
  V.webgl = () => (can ??= !!document.createElement('canvas').getContext('webgl'));  // без построения сетки
  V.FILL_NOTE = 'Цвет между электродами — интерполяция между соседними датчиками на поверхности, а не измерение. Дальше от электродов цвета нет.';
  E.on('theme', () => all.forEach((q) => (q.el.isConnected ? q.redraw() : q.close())));
  document.addEventListener('visibilitychange', () => document.hidden || all.forEach((q) => q.redraw()));
})();
