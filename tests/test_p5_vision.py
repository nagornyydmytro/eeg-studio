"""P5 зрение/воображение (28–33): стимулы и безопасность, реестр ассетов, разбиения без утечек, поиск с контролями, геометрия, перенос."""
import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from eeg_studio import offline, stimuli as ST, studies, visual_lab as VL
from eeg_studio.experiments import library_ext
from eeg_studio.ml import embeddings as EM, visual_decode as VD

H = {"X-EEG-Token": "TESTTOKEN"}


@pytest.fixture
def client():
    from eeg_studio.app import create_app

    app = create_app(port=8765, kill_switch=False, token="TESTTOKEN")
    with TestClient(app, base_url="http://127.0.0.1:8765") as c:
        yield c


def _png(seed=0, size=96, flat=None):
    from PIL import Image
    rng = np.random.default_rng(seed)
    a = np.full((size, size, 3), flat, np.uint8) if flat is not None else rng.integers(0, 255, (size, size, 3), dtype=np.uint8)
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG")
    return b.getvalue()


def _resized(data, size):
    from PIL import Image
    b = io.BytesIO()
    Image.open(io.BytesIO(data)).resize((size, size)).save(b, "PNG")
    return b.getvalue()


def _smooth(seed, size=96):
    from PIL import Image
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 255, (6, 6, 3), dtype=np.uint8)
    b = io.BytesIO()
    Image.fromarray(a).resize((size, size), Image.BICUBIC).save(b, "PNG")
    return b.getvalue()


def test_all_vision_families_present_and_every_stimulus_validates_and_renders():
    ids = {p.id for p in library_ext.VISION}
    assert {"vis_brightness", "vis_contrast", "vis_color", "vis_shapes", "vis_size", "vis_position", "vis_orientation", "vis_spatfreq", "vis_motion",
            "vis_letters", "vis_digits", "vis_words", "vis_faces", "vis_scenes", "vis_objects", "vis_animals", "vis_bank"} <= ids
    for p in library_ext.VISION + library_ext.IMAGERY_EXT:
        for c in p.classes:
            ST.validate(c.glyph)
            if not ST.parse(c.glyph).audio:
                assert VL.render_procedural(c.glyph).shape == (64, 64, 3)
    # контроль: в каждом наборе классы визуально различаются (нет двух одинаковых растров)
    for p in library_ext.VISION:
        hs = {VL._features_hash(VL.render_procedural(c.glyph))[0] for c in p.classes if c.glyph.split(":")[0] not in ("word",)}
        assert len(hs) == len([c for c in p.classes if not c.glyph.startswith("word")]), p.id


def test_imagery_ext_recall_and_free_are_separate_studies():
    assert studies.BY_ID["im_recall"].spec.label_method == "imagery_from_image"
    assert studies.BY_ID["im_free"].spec.label_method == "free_thought"
    assert studies.BY_ID["im_recall"].compat_group != studies.BY_ID["im_free"].compat_group
    p = library_ext.EXTENDED_BY_ID["im_recall"]
    assert p.delay_s >= 4.0 and p.paradigm == "imagery"
    assert studies.BY_ID["im_recall"].spec.hidden_phases == ["delay", "imagine"]


def test_motion_and_flash_safety():
    ST.validate("motion:dir=left;speed=0.12")
    with pytest.raises(ST.StimulusError):
        ST.validate("motion:dir=left;speed=2")
    assert ST.flash_safe(ST.visual_luminance_track("motion:dir=left;speed=0.12"), 30)["safe"]
    # мерцание 10 Гц с большим размахом — небезопасно
    t = np.arange(90) / 30.0
    assert not ST.flash_safe(0.5 + 0.4 * np.sign(np.sin(2 * np.pi * 10 * t)), 30)["safe"]
    for bad in ("flicker:hz=10", "shape:k=circle;hz=10", "word:t=<script>", "tone:f=440;lvl=0.9"):
        with pytest.raises(ST.StimulusError):
            ST.validate(bad)


def test_asset_registry_license_dedup_and_exif_strip(client):
    with pytest.raises(VL.AssetError, match="лиценз"):
        VL.register_file(_png(1), "a", "", "cat")
    with pytest.raises(VL.AssetError):
        VL.register_file(b"not an image", "a", "own", "cat")
    base = _smooth(1)
    a = VL.register_file(base, "первый", "own", "кошки", "k1")
    with pytest.raises(VL.AssetError, match="уже есть"):
        VL.register_file(base, "копия", "own", "кошки")
    near = VL.register_file(_resized(base, 128), "та же в другом размере", "cc0", "кошки", "k2")
    assert near["dup_group"] == a["dup_group"]  # почти-дубликат попал в группу дублей
    other = VL.register_file(_smooth(2), "другое", "own", "собаки", "d1")
    assert other["dup_group"] != a["dup_group"]
    r = client.get(f"/api/assets/{a['id']}/file", headers=H)
    assert r.status_code == 200 and r.content[:4] == b"\x89PNG"
    assert client.get(f"/api/assets/{a['id']}/file").status_code == 403  # без токена файл не отдаётся
    assert client.get("/api/assets/..%2f..%2fx/file", headers=H).status_code in (404, 400)


def test_split_has_no_leak_through_identity_or_duplicates():
    b0 = _smooth(1)
    VL.register_file(b0, "a", "own", "c1", "same")
    VL.register_file(_resized(b0, 128), "b", "own", "c1", "other")  # дубликат a, другая идентичность
    for i in range(2, 8):
        VL.register_file(_smooth(i), f"x{i}", "own", f"c{i % 3}", f"id{i}")
    assets = VL.list_assets()
    for seed in range(5):
        sp = VL.split(assets, "unseen_identity", 0.4, seed)
        assert sp["leaks"] == [] and not set(sp["train"]) & set(sp["test"])
        by = {a["id"]: a for a in assets}
        assert not {by[i]["dup_group"] for i in sp["train"]} & {by[i]["dup_group"] for i in sp["test"]}
    sc = VL.split(assets, "unseen_category", 0.4, 1)
    by = {a["id"]: a for a in assets}
    assert not {by[i]["category"] for i in sc["train"]} & {by[i]["category"] for i in sc["test"]}
    assert VL.leaks(assets, [assets[0]["id"]], [assets[0]["id"]])  # явная утечка обнаруживается


def test_retrieval_core_detects_real_signal_and_rejects_noise(monkeypatch):
    """Плановая проверка метрик на ИСКУССТВЕННЫХ признаках (линейно связанных с эмбеддингом): метод находит сигнал; на шуме — шанс.
    В проверку попадают 4 картинки из 12, поэтому одно разбиение решает мало (верный вывод примерно в 65 % из 40). Судим по 8 подряд, а идентификаторы постоянные."""
    ids = iter(range(10 ** 6))
    specs = [f"shape:k={k};size=0.2;x={x};y={y}" for k in ("circle", "square", "triangle", "cross") for x, y in ((-0.3, 0), (0.3, 0), (0, 0.3))]
    with monkeypatch.context() as mp:  # отдельный контекст: изоляция данных теста остаётся
        mp.setattr(VL.uuid, "uuid4", lambda: type("U", (), {"hex": f"{next(ids):032x}"[::-1]})())
        assets = [VL.register_procedural(s) for s in specs]
    assert len({a["id"] for a in assets}) == len(specs)
    enc = EM.LocalFeatureEncoder()
    E = np.stack([enc.encode(a) for a in assets])
    rng = np.random.default_rng(0)
    W = rng.normal(size=(E.shape[1], 30))
    aid, F, T = [], [], []
    for r in range(8):
        for i, a in enumerate(assets):
            aid.append(a["id"]); T.append(f"{a['id']}:{r}")
            F.append(E[i] @ W + rng.normal(0, 0.3, 30))
    N = rng.normal(size=(len(aid), 30))
    run = lambda X, s: VD.retrieval_core(np.array(X), np.array(aid), np.array(T), "device", seed=s, n_perm=60)
    sig, noise = [run(F, s) for s in range(8)], [run(N, s) for s in range(8)]
    rec = lambda rs: np.mean([r["metrics"]["recall@1"] for r in rs])
    chance = sig[0]["metrics"]["chance_recall@1"]
    assert rec(sig) > chance + 0.4 and sum(r["above_chance_supported"] for r in sig) >= 3
    assert abs(rec(noise) - chance) < 0.15 and sum(r["above_chance_supported"] for r in noise) <= 1
    for r in sig:
        c = r["metrics"]["controls_recall@1"]
        assert set(c) == {"shuffled_mapping", "blank_eeg", "noise_eeg", "no_eeg_prior"}
        assert not r["above_chance_supported"] or max(c.values()) < r["metrics"]["recall@1"]  # вывод «выше шанса» только если контроли хуже модели


def test_synthetic_sessions_are_labelled_and_not_claimed_as_result():
    ids = [offline.synthesize_session("vis_bank", seed=s + 1, overrides={"trials_per_class": 6}) for s in range(2)]
    r = VD.retrieval_eval(ids, n_perm=30)
    assert r["label"] == "СИНТЕТИКА" and r["practical_ready"] is False and any("синтет" in w.lower() for w in r["warnings"])
    assert not r["above_chance_supported"]  # хэш-сигнатуры классов не связаны с эмбеддингами: невиденные ассеты не распознаются
    sva = VD.single_vs_average(ids, ks=(1, 2), n_perm=20)
    assert set(sva["results"]) == {"1", "2"}


def test_attribute_geometry_and_render():
    ids = [offline.synthesize_session("vis_bank", seed=s + 3, overrides={"trials_per_class": 6}) for s in range(2)]
    a = VD.attribute_eval(ids)
    assert "x" in a["attributes"] and a["unseen_classes"] and "<svg" in a["prediction"]["svg"] and a["label"] == "СИНТЕТИКА"
    assert "baseline_constant_mae_rel" in a and "shuffled_mae_rel" in a
    svg = VD.render_geometry({"size": 0.4, "x": 0.2, "y": -0.1, "ori": 45, "lum": 0.8, "hue": 120})["svg"]
    assert 'rotate(45' in svg and "hsl(120" in svg


def test_transfer_perception_to_imagery_is_separate_analysis():
    p = [offline.synthesize_session("im_percept", seed=s + 1, overrides={"trials_per_class": 8}) for s in range(2)]
    i = [offline.synthesize_session("im_ct", seed=9, overrides={"trials_per_class": 8})]
    r = VD.transfer_perception_to_imagery(p, i)
    assert set(r["classes"]) == {"circle", "triangle"} and r["label"] == "СИНТЕТИКА" and "не смешиваются" in r["note"]


def test_asset_experiment_runs_and_unknown_asset_rejected(client):
    ids = [VL.register_procedural(f"shape:k=circle;size=0.2;x={x};y=0")["id"] for x in (-0.3, 0, 0.3)]
    r = client.post("/api/vision/run_assets", headers=H, json={"assets": ids, "trials_per_class": 5, "cue_s": 1.0, "mode": "perception"})
    assert r.status_code == 200, r.text
    assert client.post("/api/experiments/stop", headers=H, json={}).status_code == 200
    import time as _t
    for _ in range(60):  # остановка завершает запись асинхронно в цикле хаба
        if not client.get("/api/state", headers=H).json().get("recording"):
            break
        _t.sleep(0.25)
    rr = client.post("/api/vision/run_assets", headers=H, json={"assets": ["aaaaaaaaaa", "bbbbbbbbbb"]}); assert rr.status_code == 400, rr.text
    assert client.post("/api/vision/run_assets", headers=H, json={"assets": ids[:1]}).status_code == 400


def test_encoders_do_not_autodownload_and_report_unavailable():
    av = {e["id"]: e for e in EM.availability()}
    assert av["local_features"]["available"]
    for k in ("clip", "dinov2"):
        if av[k]["available"]:  # веса скачаны владельцем вручную (scripts/fetch_models.py): кодировщик работает
            assert EM.get_encoder(k).name == k
            continue
        assert av[k]["reason"]  # без весов: понятная причина и никакой автозагрузки
        with pytest.raises(EM.EncoderUnavailable):
            EM.get_encoder(k)


def test_stimuli_check_api(client):
    assert client.get("/api/stimuli/check", headers=H, params={"spec": "tone:f=440;lvl=0.2"}).json()["audio"]["safe"]
    assert client.get("/api/stimuli/check", headers=H, params={"spec": "motion:dir=up;speed=0.1"}).json()["flash"]["safe"]
    assert client.get("/api/stimuli/check", headers=H, params={"spec": "motion:dir=up;speed=3"}).status_code == 400
