// Голосовые инструкции. Готовые файлы лежат локально (data/voice) и звучат без интернета; нет файла — читает голос Windows,
// нет и его — различимые сигналы. В исследованиях, где звук сам является стимулом, подсказки отключены (cueable).
// Старт ставится по часам звуковой карты; в запись уходит фактическое время начала и длительность (событие voice_ack).
(() => {
  const E = window.EEG;
  const tr = (s) => (E.tr ? E.tr(s) : s);  // голос читает текст на языке студии
  const KEY = 'eeg.cues', VOL = 'eeg.voice.vol', LEAD = { cls: 0.22, rest: 0.42, other: 0.75 }, GAP = 0.3;
  let ctx = null, master = null, winVoice = null, on = localStorage.getItem(KEY) !== 'off';
  let vol = Math.min(1, Math.max(0, parseFloat(localStorage.getItem(VOL) ?? '0.8'))) || 0;
  let info = null, tones = [], playing = [], timers = [];
  const bufs = new Map();  // ключ файла -> AudioBuffer
  const synth = window.speechSynthesis;
  const pick = () => { if (synth) winVoice = synth.getVoices().find((v) => v.lang.toLowerCase().startsWith(E.lang || 'ru') && v.localService) || null; };
  if (synth) { pick(); synth.onvoiceschanged = pick; }
  const ac = () => {
    try {
      if (!ctx) { ctx = new (window.AudioContext || window.webkitAudioContext)(); master = ctx.createGain(); master.gain.value = vol; master.connect(ctx.destination); }
      if (ctx.state === 'suspended') ctx.resume();
    } catch (e) { ctx = null; }
    return ctx;
  };
  // момент звуковых часов -> performance.now(), с задержкой вывода, если браузер её сообщает
  const perfAt = (t) => {
    const s = ctx.getOutputTimestamp ? ctx.getOutputTimestamp() : null;
    return s && s.performanceTime > 0 ? s.performanceTime + (t - s.contextTime) * 1000 : performance.now() + (t - ctx.currentTime + (ctx.outputLatency || ctx.baseLatency || 0)) * 1000;
  };
  function tone(f, at, dur, v) {
    const c = ac(); if (!c) return;
    const t0 = c.currentTime + at, o = c.createOscillator(), g = c.createGain();
    o.type = 'sine'; o.frequency.value = f;
    g.gain.setValueAtTime(0.0001, t0); g.gain.exponentialRampToValueAtTime(v || 0.12, t0 + 0.03); g.gain.exponentialRampToValueAtTime(0.0001, t0 + dur);
    o.connect(g); g.connect(master); o.start(t0); o.stop(t0 + dur + 0.05);
    tones.push(o); o.onended = () => { tones = tones.filter((n) => n !== o); };
  }
  function log(p, status) {
    if (p.logged) return; p.logged = true;
    E.voiceLog = [...(E.voiceLog || []).slice(-199), { key: p.key, status, planned_ms: p.planned, late_ms: p.late, dur_ms: p.dur }];
    if (!p.ref || !E.state || !E.state.recording) return;
    E.api('/api/events', { kind: 'voice_ack', run_id: E.state.recording.run_id, ref_event_id: p.ref.event_id, label_source: 'system', provenance: 'system', source_role: 'studio_ui',
      phase: p.ref.phase, ...(p.ref.trial >= 0 ? { trial: p.ref.trial } : {}), payload: { key: p.key, status, planned_ms: p.planned, late_ms: p.late, dur_ms: p.dur },
      client: { perf_ms: Math.min(p.perf, performance.now()), epoch: E.clockEpoch, time_origin_ms: performance.timeOrigin, visibility: document.visibilityState } }).catch(() => {});
  }
  function silence() {  // новая инструкция прерывает прежнюю: наложения нет
    timers.forEach(clearTimeout); timers = [];
    tones.forEach((o) => { try { o.stop(); } catch (e) { /* уже остановлен */ } }); tones = [];
    const was = playing; playing = [];
    was.forEach((p) => {
      const left = ctx && p.t0 != null ? p.t0 + p.dur / 1000 - ctx.currentTime : 0;
      if (p.src) { p.src.onended = null; try { p.src.stop(); } catch (e) { /* уже остановлен */ } }
      if (p.src && ctx.currentTime < p.t0) return log({ ...p, perf: performance.now(), dur: 0 }, 'skipped');
      log(left > 0.05 ? { ...p, dur: Math.max(0, Math.round(p.dur - left * 1000)) } : p, left > 0.05 || p.win ? 'cut' : 'played');
    });
    if (synth) synth.cancel();
  }
  const file = (text) => info && info.ready[text];
  async function buffer(text) {
    const f = file(text); if (!f || bufs.has(f.key)) return;
    const r = await fetch('/api/voice/file/' + f.key, { headers: { 'X-EEG-Token': E.token } }); if (!r.ok) return;
    bufs.set(f.key, await ac().decodeAudioData(await r.arrayBuffer()));
  }
  // Фразы одна за другой; at — секунды от текущего момента. Возвращает момент окончания (с) от текущего.
  function speak(texts, at, ref) {
    const c = ac(); let t = at;
    texts.filter(Boolean).forEach((text) => {
      const f = file(text), b = f && bufs.get(f.key), start = t;
      if (c && c.state === 'running' && b) {
        const s = c.createBufferSource(), t0 = c.currentTime + start, want = performance.now() + start * 1000; s.buffer = b; s.connect(master); s.start(t0);
        const p = { src: s, key: f.key, t0, perf: want, planned: Math.round(start * 1000), late: 0, dur: Math.round(b.duration * 1000), ref };
        timers.push(setTimeout(() => { p.perf = perfAt(t0); p.late = Math.round(p.perf - want); }, start * 1000 + 120));  // фактическое время по часам звуковой карты
        s.onended = () => { playing = playing.filter((x) => x !== p); log(p, 'played'); }; playing.push(p); t += b.duration + GAP;
      } else if (synth && winVoice) {
        const u = new SpeechSynthesisUtterance(tr(text)); u.voice = winVoice; u.lang = winVoice.lang; u.volume = vol; const want = performance.now() + start * 1000;
        const p = { win: true, key: 'windows', perf: want, planned: Math.round(start * 1000), late: 0, dur: 0, ref };
        u.onstart = () => { p.perf = performance.now(); p.late = Math.round(p.perf - want); playing.push(p); };
        u.onend = () => { if (!playing.includes(p)) return; playing = playing.filter((x) => x !== p); p.dur = Math.round(performance.now() - p.perf); log(p, 'fallback'); };
        timers.push(setTimeout(() => synth.speak(u), start * 1000)); t += 0.5 + tr(text).length * 0.075 + GAP;
      }
    });
    return t;
  }
  const canSay = (text) => !!(text && ((file(text) && bufs.has(file(text).key)) || winVoice));
  const sys = (n) => (info ? info.system[n] : { ready: 'Приготовьтесь.', end: 'Готово. Можно открыть глаза.', lost: 'Связь потеряна.', paused: 'Пауза.' }[n]) || '';
  const PATTERNS = {
    prep: () => { tone(523, 0, 0.18); tone(659, 0.22, 0.18); tone(784, 0.44, 0.28); },   // восходящее трезвучие
    rest: () => tone(330, 0, 0.35, 0.1),                                                 // низкий мягкий тон
    end: () => { tone(784, 0, 0.18); tone(659, 0.22, 0.18); tone(523, 0.44, 0.3); },     // нисходящее
    go: () => tone(880, 0, 0.2),
  };
  function count(i) { for (let k = 0; k <= Math.min(i, 3); k++) tone(660 + 110 * Math.min(i, 3), k * 0.28, 0.16); }  // класс i -> i+1 сигналов
  const begin = (left, ref) => { if (left > 1.4) speak([sys('begin')], left - 1.3, ref); };
  E.cue = {
    get on() { return on; }, get volume() { return vol; }, get info() { return info; },
    set(v) { on = !!v; localStorage.setItem(KEY, v ? 'on' : 'off'); if (!v) silence(); },
    setVolume(v) { vol = Math.min(1, Math.max(0, v)); localStorage.setItem(VOL, vol); if (master) master.gain.value = vol; },
    hasVoice: () => !!(winVoice || (info && Object.keys(info.ready).length)),
    async load() { info = await E.api('/api/voice'); return info; },
    prime() { ac(); if (synth && !winVoice) pick(); },   // вызывать из пользовательского жеста (кнопка «Начать»)
    // заранее загружает фразы протокола, чтобы команда не ждала чтения файла; не дольше 3 с
    async prepare(p) {
      this.prime(); if (!on) return;
      try {
        if (!info) await this.load();
        const need = [...Object.values(info.system), ...(p ? [p.instruction, ...(p.classes || []).map((c) => c.cue)] : [])];
        await Promise.race([Promise.all(need.map((t) => buffer(t).catch(() => {}))), new Promise((r) => setTimeout(r, 3000))]);
      } catch (e) { /* останется голос Windows или сигналы */ }
    },
    // kind: prep | rest | end | go | cls ; o: {text, idx, dur, ref} — ref: событие начала этапа, к которому относится фраза
    fire(kind, o = {}) {
      if (!on) return;
      silence();
      if (kind === 'cls') { if (canSay(o.text)) { tone(700, 0, 0.14); speak([o.text], LEAD.cls, o.ref); } else count(o.idx || 0); return; }
      PATTERNS[kind] && PATTERNS[kind]();
      if (kind === 'rest') { if (o.dur >= 4) speak([sys('rest')], LEAD.rest, o.ref); return; }  // в коротком отдыхе только сигнал
      if (kind === 'prep') {
        const f = o.text && file(o.text), r = file(sys('ready')), est = o.text ? (f ? f.dur : 0.5 + tr(o.text).length * 0.075) : 0;
        const fits = o.text && LEAD.other + (r ? r.dur : 1.3) + GAP + est + 0.5 <= (o.dur || 0);  // инструкция звучит, только если успевает закончиться до первого этапа
        const end = speak([sys('ready'), fits ? o.text : ''], LEAD.other, o.ref);
        if (o.dur && end + 1.4 <= o.dur) begin(o.dur, o.ref);
        return;
      }
      if (kind === 'end') speak([sys('end')], LEAD.other);
    },
    begin(left) { if (on) begin(left); },
    async read(texts) { if (!on) return; silence(); await Promise.race([Promise.all(texts.map((t) => buffer(t).catch(() => {}))), new Promise((r) => setTimeout(r, 700))]); if (on) speak(texts, 0.05); },
    say(name) { if (!on) return; silence(); speak([sys(name)], 0.05); },
    stop: silence,
  };
  E.on('hello', () => E.cue.load().catch(() => {}));

  // ---------- настройка: громкость, включение, готовность фраз ----------
  let pop = null, poll = 0;
  const close = () => { if (pop) pop.remove(); pop = null; clearInterval(poll); };
  async function openPop() {
    if (pop) return close();
    const st = await E.cue.load(); pop = document.createElement('div'); pop.className = 'profile-pop voice-pop'; document.body.appendChild(pop);
    const draw = (s) => {
      const n = Object.keys(s.ready).length, m = s.missing;
      $('#vStat').textContent = s.job.running ? 'Озвучиваю новые фразы…' : m ? `Готово фраз: ${n}, не озвучено: ${m}` : `Все фразы готовы (${n})`;
      $('#vErr').textContent = !s.job.running && s.job.error ? s.job.error : m && !s.has_key ? 'Пока их читает голос Windows.' : '';
      $('#vGen').classList.toggle('hidden', !m || !s.has_key || s.job.running);
    };
    pop.innerHTML = `<div class="profile-pop-h">Голос</div><div class="voice-body"><label class="switch"><input type="checkbox" id="vOn" ${on ? 'checked' : ''}><i></i><span>Голосовые инструкции</span></label>
      <label class="voice-vol"><span>Громкость</span><input type="range" id="vVol" min="0" max="100" value="${Math.round(vol * 100)}"></label><div class="mut" id="vStat"></div><div class="mut" id="vErr"></div></div>
      <div class="profile-pop-actions"><button id="vTest">Послушать</button><button id="vGen" title="Тексты новых инструкций отправятся в ElevenLabs. Имена и записи не отправляются.">Озвучить новые</button></div>`;
    const b = $('#voiceBtn').getBoundingClientRect(); pop.style.left = b.right + 10 + 'px'; pop.style.bottom = Math.max(12, window.innerHeight - b.bottom) + 'px';
    draw(st);
    const test = async () => { await E.cue.prepare(); E.cue.say('test'); };
    $('#vOn').onchange = (e) => { E.cue.set(e.target.checked); paint(); };
    $('#vVol').oninput = (e) => E.cue.setVolume(e.target.value / 100); $('#vVol').onchange = test; $('#vTest').onclick = test;
    $('#vGen').onclick = E.guard(async () => {
      await E.api('/api/voice/generate', {}); draw({ ...st, job: { running: true } });
      poll = setInterval(E.guard(async () => { const s = await E.cue.load(); if (pop) draw(s); if (!s.job.running) clearInterval(poll); }), 1500);
    });
  }
  const paint = () => { const b = $('#voiceBtn'); if (b) b.innerHTML = window.icon(on ? 'volume' : 'volume-off'); };
  E.paintVoice = paint;
  document.addEventListener('DOMContentLoaded', () => { paint(); const b = $('#voiceBtn'); if (b) b.onclick = (e) => { e.stopPropagation(); E.guard(openPop)(); }; });
  document.addEventListener('click', (e) => { if (pop && !pop.contains(e.target)) close(); });
})();
