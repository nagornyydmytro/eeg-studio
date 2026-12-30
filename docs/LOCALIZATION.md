# Localization

EEG Studio speaks Russian and English. This page explains how translation works and how to add a language.

## How it works

- Russian strings in the source code are the message ids. They stay in the code; there are no string keys.
- Translations live in `eeg_studio/locales/<language>/*.json`: `{"Russian text": "Translation"}`. Every file in the folder is merged. The split into files (`core`, `analysis`, `guides`, ...) is only for convenience. Two files that translate the same id differently are an error.
- Text is translated at the point where it leaves the program, never inside the calculations:
  - in the browser by `web/js/i18n.js` (page text, tooltips, canvas text, dates). In Russian this file is not loaded at all;
  - on the server by `eeg_studio/i18n.py` (error messages, PNG and PDF reports, CSV files, export folders, launcher messages).
- Recordings, saved reports, their digests and API data always hold the source strings, so switching the language never changes data.
- Names typed by the user (participants, own studies, word lists, notes) are never translated. In HTML put them inside `E.who(name)` or an element with `translate="no"`; on the server they come from `own_texts()` in `eeg_studio/i18n_server.py`.

The language is chosen in Settings and on the first screen. A new installation follows the language of Windows (Russian for ru, uk and be; English otherwise). An installation that already has data stays Russian until changed.

## Message ids

| Rule | Example |
|---|---|
| Variables become numbered slots, in order of appearance | `f"Осталось {n} мин"` -> `Осталось {0} мин` |
| Slots may be reordered or repeated, but all must be present | `{1} of {0}` |
| Plural forms: first for exactly 1, last for everything else | `{0} {0\|recording\|recordings}` |
| Spaces and punctuation at the edges are ignored | `Готово.` and `Готово` are one id |
| Case of the first letter is matched automatically | `пульс` uses `Пульс` |
| Quotes and decimal commas are converted | `«...»` -> `“...”`, `1,5` -> `1.5` |

Text assembled from several pieces is split and translated piece by piece. A piece with no translation stays Russian and is recorded: `GET /api/language/missing` (server) and `EEG_I18N.missing()` (browser console).

## Commands

```
python scripts/i18n_extract.py --check                  what is not translated yet, by file (exit code 1 if anything)
python scripts/i18n_extract.py --check --lang de        the same for another language
python scripts/i18n_extract.py --unused                 translations that no longer have a source string
python scripts/i18n_extract.py --todo todo.json         missing strings as a file to fill in
python scripts/i18n_extract.py --template de            start a new language
```

Strings that must not be translated (stimulus word lists, Russian pronunciation, regular expressions) are listed in `scripts/i18n_ignore.json`, each with a reason. Do not use it to hide interface text.

## Adding a language

1. Run `python scripts/i18n_extract.py --template de`. It creates `eeg_studio/locales/de/` with the English text beside every id.
2. Edit `_meta.json`: `name` (in the language itself), `decimal` (`","` or `"."`), `locale` for dates (for example `de-DE`).
3. Fill in `text` beside each English line (or replace the whole value with the translated string). Anything missing falls back to English.
4. Run `--check --lang de`, then `python -m pytest tests/test_i18n.py`. The new language appears in Settings by itself.
5. Look at the screens: `python scripts/e2e_i18n.py <folder>` walks through every screen and saves screenshots.

Use the terms of international EEG practice: electrode, reference, impedance, artifact, eyes open / eyes closed, trial, block, participant, recording. Keep the caution of the original: "no difference was found" is not "there is no difference".

Languages with more than two plural forms are not supported by the `{0|one|other}` syntax; choose wording that does not depend on the number.

## Voice

Prerecorded phrases exist for Russian and English. The English set is in `assets/voice-en` (Kokoro-82M, Apache-2.0). Without prerecorded files the browser reads the text with an installed Windows voice of that language, or plays tones.

To generate a set on your own computer, in a separate environment:

```
python -m venv tts-venv
tts-venv\Scripts\pip install kokoro-onnx soundfile
set EEG_KOKORO_DIR=<folder with kokoro-v1.0.onnx and voices-v1.0.bin>
tts-venv\Scripts\python scripts/voice_generate_local.py --lang en --pack assets/voice-en
```

Only new or changed phrases are generated. Cue lengths are read from the files, so stage timing and the analysed part of each trial follow the voice that was actually used. The engine supports en, es, fr, it, pt, hi, ja and zh; pass a suitable `--voice`. Texts where the spoken form should differ from the screen are in `SPEECH_EN` and `SPOKEN_EN` in `eeg_studio/voice.py`.

Russian phrases recorded with ElevenLabs stay in the local data folder. They are not in the repository or the installer: the terms do not clearly allow relicensing them with an open project.
