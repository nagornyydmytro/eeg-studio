"""Сквозная проверка на ЖИВОМ сервере (симулятор, реальное время):
эксперимент -> запись -> второй сеанс -> обучение -> независимая оценка -> модель -> привязка -> тестовый режим.

Запуск: сервер уже работает (python -m eeg_studio.app), затем:  python scripts/e2e_live.py
Реальные действия Windows не выполняются (источник — симулятор, управление заблокировано).
"""
from __future__ import annotations

import os
import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import json
import re
import sys
import time
import urllib.request

BASE = f"http://127.0.0.1:{os.environ.get('EEG_STUDIO_PORT', '8765')}"


def token() -> str:
    html = urllib.request.urlopen(BASE + "/", timeout=10).read().decode("utf-8")
    return re.search(r'name="eeg-token" content="([^"]+)"', html).group(1)


TOKEN = token()


def api(path: str, body=None, method=None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, method=method or ("GET" if body is None else "POST"),
                                 headers={"X-EEG-Token": TOKEN, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return {"_status": e.code, "_body": e.read().decode()[:300]}


def run_experiment(pid: str, ov: dict, seed: int) -> str:
    snap = api("/api/experiments/start", {"id": pid, "overrides": ov, "record": True, "seed": seed})
    assert "protocol" in snap, snap
    print(f"  эксперимент {pid} запущен, всего ~{snap['total']:.0f} с", flush=True)
    t0 = time.time()
    while True:
        time.sleep(3)
        st = api("/api/state")
        e = st["experiment"]
        if e and (e["finished"] or e["aborted"]):
            break
        if time.time() - t0 > snap["total"] + 60:
            raise TimeoutError("эксперимент завис")
    time.sleep(1)
    sess = api("/api/sessions")["sessions"]
    return sess[0]["id"]


def main() -> int:
    ov = {"trials_per_class": 6, "cue_s": 4.0, "rest_s": 4.5, "rest_jitter": 0.3, "prep_s": 2.0}
    st = api("/api/state")
    assert st["source"]["simulated"] and st["source"]["kind"] == "simulator", "ожидается симулятор"
    print("1. Проведение экспериментов (реальное время, симулятор)")
    ids = [run_experiment("mi_lr", ov, seed=11), run_experiment("mi_lr", ov, seed=12)]
    for sid in ids:
        info = api(f"/api/sessions/{sid}")
        m = info["meta"]
        cues = [e for e in info["events"] if e["kind"] == "segment_start" and e["phase"] == "cue"]
        print(f"  сессия {sid}: {info['duration']:.0f} с, {m['source_kind']}, меток подсказок {len(cues)}")
        assert m["source_kind"] == "simulator" and len(cues) == 12 and info["duration"] > 100
    print("1b. Replay записи")
    api("/api/source", {"kind": "replay", "session_id": ids[0]})
    api("/api/replay", {"speed": 4, "paused": False})
    p0 = api("/api/state")["replay"]["pos"]
    time.sleep(3)
    p1 = api("/api/state")["replay"]["pos"]
    print(f"  позиция replay: {p0:.1f} -> {p1:.1f} с")
    assert p1 > p0 + 2, "replay не продвигается"
    api("/api/source", {"kind": "simulator"})
    assert api("/api/state")["source"]["kind"] == "simulator"
    print("2. Обучение")
    assert api("/api/train", {"sessions": ids}).get("started")
    while True:
        time.sleep(2)
        s = api("/api/train/state")
        if not s["running"]:
            break
    assert not s.get("error"), s
    res = api("/api/train/result")
    t = res["test"]
    print(f"  лучший: {res['algorithm_name']}; bAcc={t['balanced_accuracy']:.2f} F1={t['macro_f1']:.2f} "
          f"latency={t['latency_ms']:.0f} мс; ложных/мин={t['false_activations_per_min']}; сплит: {res['data']['split']}")
    print("  кандидаты:", {c['id']: round(c['cv_bacc'], 2) for c in res['candidates'] if c['ok']})
    print("  проверки:", res["checks"]["flags"] or "флагов нет", "| перемешанные метки:", round(res["checks"]["shuffled_labels"], 2))
    assert "независимый сеанс" in res["data"]["split"] and res["label"] == "СИНТЕТИКА"
    assert t["balanced_accuracy"] > 0.6
    print("3. Модель и тестовая привязка команды")
    assert api("/api/model/load", {"id": res["id"]})["model"]["label"] == "СИНТЕТИКА"
    b = api("/api/control/binding", {"class_id": "left", "action": "click_left", "threshold": 0.6, "debounce": 2, "cooldown_s": 1})
    assert any(x["class_id"] == "left" for x in b["bindings"])
    # реальное управление должно быть заблокировано
    r = api("/api/control/mode", {"real_enabled": True, "confirm": "ВКЛЮЧИТЬ"})
    assert r.get("_status") == 409, r
    print("  реальное управление заблокировано:", r["_body"])
    # replay записи (даже не синтетической) тоже только тестовый режим
    api("/api/source", {"kind": "replay", "session_id": ids[0]})
    r2 = api("/api/control/mode", {"real_enabled": True, "confirm": "ВКЛЮЧИТЬ"})
    assert r2.get("_status") == 409, r2
    print("  replay: реальное управление заблокировано:", r2["_body"])
    api("/api/source", {"kind": "simulator"})
    api("/api/model/load", {"id": res["id"]})
    api("/api/experiments/start", {"id": "mi_lr", "overrides": {"trials_per_class": 3, "cue_s": 4, "rest_s": 3, "rest_jitter": 0.2, "prep_s": 1}, "record": False, "seed": 5})
    seen = 0
    t0 = time.time()
    while time.time() - t0 < 45:
        time.sleep(2)
        c = api("/api/control/state")
        seen = len([l for l in c["log"] if l.get("event") == "decision"])
        if seen:
            break
    print(f"  тестовых намерений в журнале: {seen}")
    c = api("/api/control/state")
    assert c["real_enabled"] is False and c["test_mode"] is True
    api("/api/experiments/stop", {})
    st = api("/api/state")
    print(f"  аварийная клавиша активна: {st['kill_active']}; эмуляция: источник={st['source']['kind']}")
    api("/api/control/kill", {})
    ck = api("/api/control/state")
    assert ck["real_enabled"] is False and ck["kill_reason"], ck
    print("  кнопка «Стоп»: kill_reason =", ck["kill_reason"])
    import pathlib
    out = pathlib.Path(__file__).resolve().parent.parent / "quality" / "e2e_result.json"
    out.write_text(json.dumps({"sessions": ids, "algorithm": res["algorithm_name"], "test": t, "split": res["data"]["split"],
                               "candidates": {c["id"]: c["cv_bacc"] for c in res["candidates"] if c["ok"]},
                               "checks": res["checks"], "label": res["label"], "kill_active": st["kill_active"]},
                              ensure_ascii=False, indent=1, default=str), "utf-8")
    print("ГОТОВО: сквозной сценарий пройден")
    return 0


if __name__ == "__main__":
    sys.exit(main())
