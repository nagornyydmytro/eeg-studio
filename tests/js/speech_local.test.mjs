// Слышимые слова произносит только голос самого компьютера.
import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';

const src = readFileSync(new URL('../../web/js/stimuli.js', import.meta.url), 'utf-8');

function run(voices) {
  const said = [], notes = [];
  const window = { speechSynthesis: { getVoices: () => voices, speak: (u) => said.push(u), cancel() {} } };
  const EEG = { toast: (t) => notes.push(t), esc: (x) => x, t: (x) => x, on() {} };
  new Function('window', 'EEG', 'SpeechSynthesisUtterance', 'document', 'MutationObserver', src)(window, EEG, function (text) { this.text = text; }, { addEventListener() {}, querySelector: () => null, querySelectorAll: () => [] }, class { observe() {} });
  return { ms: EEG.playStim('speech:t=дом'), said, notes };
}

test('a network voice is never used', () => {
  const r = run([{ lang: 'ru-RU', localService: false }]);
  assert.equal(r.ms, 0);
  assert.equal(r.said.length, 0);
  assert.equal(r.notes.length, 1);
});

test('a local voice speaks the word', () => {
  const local = { lang: 'ru-RU', localService: true };
  const r = run([{ lang: 'ru-RU', localService: false }, local]);
  assert.equal(r.said[0].voice, local);
  assert.ok(r.ms > 0);
});
