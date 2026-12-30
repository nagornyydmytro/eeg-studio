"""Прослушать все готовые фразы по порядку: служебные, команды, инструкции. Сеть не используется. Закройте окно, чтобы остановить."""
import sys
import time
import winsound
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from eeg_studio import voice  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
TITLES = {"system": "Сообщения студии", "cue": "Команды", "instruction": "Инструкции к экспериментам"}
ready, seen, n = voice.plan()["ready"], set(), 0
todo = [(k, f) for k in TITLES for f in voice.phrases() if f["kind"] == k and f["text"] in ready]
total = len({ready[f["text"]]["key"] for _, f in todo})
last = None
if len(sys.argv) > 1:  # только созданные за последние N минут
    since = time.time() - 60 * float(sys.argv[1])
    todo = [(k, f) for k, f in todo if (voice.root() / (ready[f["text"]]["key"] + ".wav")).stat().st_mtime > since]
    total = len({ready[f["text"]]["key"] for _, f in todo})
print("\n  Голосовые фразы EEG Studio. Чтобы остановить, закройте окно.")
time.sleep(2)
for kind, f in todo:
    key = ready[f["text"]]["key"]
    if key in seen:
        continue
    seen.add(key)
    n += 1
    if kind != last:
        print(f"\n  {TITLES[kind]}\n")
        last = kind
    print(f"  {n:>3} из {total}  {f['say']}", flush=True)
    winsound.PlaySound(str(voice.root() / f"{key}.wav"), winsound.SND_FILENAME)
    time.sleep(0.6)
print("\n  Это все фразы. Окно закроется через минуту.")
time.sleep(60)
