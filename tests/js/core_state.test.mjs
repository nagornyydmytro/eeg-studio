// node --test tests/js/core_state.test.mjs — опоздавший ответ сервера не оставляет на экране «нет сигнала» при живой плате.
import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

test('спектр исправляет устаревшее состояние связи', () => {
  const win = { document: { querySelector: () => ({ content: 't' }), querySelectorAll: () => [], addEventListener() {} }, localStorage: { getItem: () => null }, addEventListener() {}, console };
  win.window = win;
  const ctx = vm.createContext(win); vm.runInContext(fs.readFileSync(new URL('../../web/js/core.js', import.meta.url), 'utf8'), ctx);
  const E = win.EEG, seen = []; E.on('stream', (m) => seen.push(m.live));
  const snap = { live: false, battery: 76, source: null };
  E.applyState({ ...snap }); E.emit('stream', { live: true, battery: 76 }); E.applyState({ ...snap });  // ответ собран раньше, пришёл позже
  E.emit('spectrum', { live: true }); E.emit('spectrum', { live: true });
  assert.equal(E.state.live, true); assert.equal(E.state.battery, 76); assert.deepEqual(seen, [true, true]);
});

test('опоздавший снимок не отменяет на экране данное согласие', () => {
  const win = { document: { querySelector: () => ({ content: 't' }), querySelectorAll: () => [], addEventListener() {} }, localStorage: { getItem: () => null }, addEventListener() {}, console };
  win.window = win;
  vm.runInContext(fs.readFileSync(new URL('../../web/js/core.js', import.meta.url), 'utf8'), vm.createContext(win));
  const E = win.EEG, snap = (rev, given) => { const p = { id: 'a', active: true, consent: { given } }; return { source: null, live: true, people_rev: rev, profiles: [p], profile: p }; };
  E.applyState(snap(1, false)); E.applyState(snap(2, true)); E.applyState({ ...snap(1, false), live: false });  // собран до согласия, пришёл после него
  assert.equal(E.state.profile.consent.given, true); assert.equal(E.state.profiles[0].consent.given, true); assert.equal(E.state.live, false);
  E.applyState(snap(3, false)); assert.equal(E.state.profile.consent.given, false);  // отзыв согласия виден
});
