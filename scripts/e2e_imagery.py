"""Сквозная проверка «Мысленных образов» на ЖИВОМ сервере (симулятор, реальное время, временный профиль).

Профиль создаётся и удаляется скриптом; данные владельца не затрагиваются. Все результаты СИНТЕТИЧЕСКИЕ.
Запуск: сервер уже работает (python -m eeg_studio.app), затем:  python scripts/e2e_imagery.py
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
from eeg_studio import labguard as _labguard  # noqa: E402

_labguard.protect()  # не мешать записи с платы

import json
import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from e2e_live import api, run_experiment  # noqa: E402

OV = {"trials_per_class": 6, "prep_s": 2.0, "rest_s": 4.0, "rest_jitter": 0.3, "show_s": 1.0, "delay_s": 0.8, "delay_jitter": 0.2, "cue_s": 3.0}
POS = ["O1", "Oz", "O2", "P3", "Pz", "P4"]


def wait_train() -> dict:
    while True:
        time.sleep(2)
        s = api("/api/train/state")
        if not s["running"]:
            assert not s.get("error"), s
            return api("/api/train/result")


def main() -> int:
    out: dict = {"synthetic": True}
    st0 = api("/api/state")
    assert st0["source"]["simulated"], "ожидается симулятор"
    orig = st0["profile"]["id"]
    prof = api("/api/profiles", {"name": "e2e-imagery-temp"})["profile"]
    api("/api/profiles/switch", {"id": prof["id"]})
    try:
        r = api("/api/positions", {"positions": POS})
        assert r["positions"] == POS
        print("1. Протокол im_cst: два обучающих сеанса и контроль (реальное время, симулятор)")
        s1 = run_experiment("im_cst", OV, seed=21)
        s2 = run_experiment("im_cst", OV, seed=22)
        c1 = run_experiment("im_control", OV, seed=23)
        for sid, kind in ((s1, "imagery"), (s2, "imagery"), (c1, "control")):
            info = api(f"/api/sessions/{sid}")
            m, ev = info["meta"], info["events"]
            phases = [e["phase"] for e in ev if e["kind"] == "segment_start"]
            assert m["source_kind"] == "simulator" and m["positions"] == POS and m["profile_id"] == prof["id"]
            assert m["experiment"]["category"] == "imagery" and m["experiment"]["task_kind"] == kind, m["experiment"]
            n_im = phases.count("imagine")
            assert n_im == 18 and phases.count("show") == 18 and phases.count("delay") == 18, (n_im, phases.count("show"))
            # порядок внутри испытания: rest -> show -> delay -> imagine
            seq = [e["phase"] for e in ev if e["kind"] == "segment_start" and e["phase"] != "prep"]
            assert all(seq[i:i + 4] == ["rest", "show", "delay", "imagine"] for i in range(0, 72, 4)), seq[:8]
            print(f"  {sid}: {kind}, {info['duration']:.0f} с, испытаний {n_im}, электроды {m['positions']}")
        out["sessions"] = {"train": [s1, s2], "control": c1}

        print("2. Обучение и независимая оценка")
        assert api("/api/train", {"sessions": [s1, s2]}).get("started")
        res = wait_train()
        t = res["test"]
        print(f"  лучший: {res['algorithm_name']}; bAcc={t['balanced_accuracy']:.2f} (шанс {t['chance']:.2f}) F1={t['macro_f1']:.2f}; "
              f"p={t['permutation']['p_value']:.4f}; между сеансами {t['session_stability']['mean']:.2f}; "
              f"ложных в покое/мин={t['rest']['false_per_min']}; задержка {t['latency_ms']:.0f} мс")
        print("  кандидаты:", {c["id"]: round(c["cv_bacc"], 2) for c in res["candidates"] if c["ok"]})
        print("  предупреждения:", res["warnings"])
        assert res["label"] == "СИНТЕТИКА" and res["paradigm"] == "imagery" and res["selection"]["test_used"] is False
        assert t["permutation"]["p_value"] < 0.01 and t["balanced_accuracy"] > 0.8
        assert any("один день" in w for w in res["warnings"]), "должно быть предупреждение о сеансах в один день"
        assert res["validated"] is False
        out["train"] = {"algorithm": res["algorithm_name"], "test": t, "candidates": {c["id"]: c["cv_bacc"] for c in res["candidates"] if c["ok"]},
                        "warnings": res["warnings"], "checks": res["checks"], "split": res["data"]["split"]}

        print("3. Контроль: та же модель на записи без представления")
        ctl = api(f"/api/models/{res['id']}/control", {"sessions": [c1]})
        print(f"  bAcc={ctl['balanced_accuracy']:.2f} (шанс {ctl['chance']:.2f}) p={ctl['permutation']['p_value']:.3f} -> {ctl['verdict']}")
        assert ctl["permutation"]["p_value"] > 0.05 and ctl["balanced_accuracy"] < 0.5
        out["control"] = ctl

        print("4. Слепая проверка в реальном времени")
        assert api("/api/model/load", {"id": res["id"]})["model"]["paradigm"] == "imagery"
        snap = api("/api/experiments/start", {"id": "im_cst", "overrides": {**OV, "trials_per_class": 4}, "record": True, "realtime_check": True, "seed": 31})
        assert snap["protocol"] == "im_cst"
        seen_class_in_imagine = False
        t0 = time.time()
        while time.time() - t0 < 200:
            time.sleep(0.4)
            e = api("/api/state")["experiment"]
            if e["phase"] in ("delay", "imagine") and e["class_id"] is not None:
                seen_class_in_imagine = True
            if e["finished"] or e["aborted"]:
                break
        time.sleep(1.5)
        assert not seen_class_in_imagine, "класс раскрыт в паузе/представлении"
        chk = api("/api/imagery/checks")
        last = chk["checks"][0]
        print(f"  проверка: верно {last['correct']} из {last['n_trials']} (шанс {last['chance']:.2f}); синтетика={last['synthetic']}; "
              f"медиана первого уверенного решения {last['median_first_confident_s']} с")
        assert last["n_trials"] == 12 and last["synthetic"] is True and last["accuracy"] >= 0.6
        out["realtime_check"] = last

        print("5. Изоляция профилей")
        other = api("/api/profiles", {"name": "e2e-imagery-other"})["profile"]
        api("/api/profiles/switch", {"id": other["id"]})
        assert api("/api/sessions")["sessions"] == [] and api("/api/models")["models"] == []
        assert api("/api/imagery/checks")["checks"] == []
        r = api("/api/train", {"sessions": [s1, s2]})
        assert r.get("_status") == 400, r
        r = api(f"/api/models/{res['id']}/control", {"sessions": [c1]})
        assert r.get("_status") == 404, r
        print("  чужой профиль: записей, моделей и проверок нет; обучение и контроль на чужих данных отклонены")
        api("/api/profiles/switch", {"id": prof["id"]})
        assert len(api("/api/sessions")["sessions"]) >= 4 and api("/api/models")["models"]
        api("/api/profiles/switch", {"id": orig})
        api(f"/api/profiles/{other['id']}", None, "DELETE")
        out["isolation"] = "ok"
    finally:
        try:
            cur = api("/api/state")["profile"]["id"]
            if cur != orig:
                api("/api/profiles/switch", {"id": orig})
            api(f"/api/profiles/{prof['id']}", None, "DELETE")
            for p in api("/api/profiles")["profiles"]:
                if p["name"].startswith("e2e-imagery-"):
                    api(f"/api/profiles/{p['id']}", None, "DELETE")
        except Exception as e:  # noqa: BLE001
            print("очистка:", e)
    # электроды исходного профиля не менялись: у временного профиля свои настройки
    path = pathlib.Path(__file__).resolve().parent.parent / "quality" / "imagery_e2e_result.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), "utf-8")
    print("ГОТОВО: сквозной сценарий «Мысленные образы» пройден (СИНТЕТИКА)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
