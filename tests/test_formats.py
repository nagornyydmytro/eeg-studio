"""Чтение и запись файлов ЭЭГ: круговая проверка, шкалы и единицы, разрывы, испорченные файлы. Сверка с MNE, pyEDFlib, pybv и pyxdf — scripts/check_hardware_optional.py."""
import json
import struct
import time
import zipfile
import zlib

import numpy as np
import pytest
from fastapi.testclient import TestClient
from scipy.io import savemat

from eeg_studio import formats as F, formats_out as FO, importers as IM, profiles, storage

RNG = np.random.default_rng(0)
ADC = RNG.integers(0, 4096, (3210, 3)).astype(np.uint16)
NAMES = ["C3", "Cz", "C4"]


def _record(x=ADC, unit="отсч. АЦП (12 бит)", gaps=(), dtype="uint16", simulated=False, **meta):
    """Запись студии с разрывами (перед каким отсчётом, сколько потеряно)."""
    w = storage.new_writer({"title": "t", "source_kind": "simulator" if simulated else "device", "fs": 500.0, "n_channels": x.shape[1], "unit": unit, "simulated": simulated, "adc_max": 4095.0,
                            "positions": NAMES[:x.shape[1]], "started": 1.7e9, **meta}, fs=500.0, n_channels=x.shape[1], dtype=dtype, threaded=False)
    at = 0
    for s, lost in [*gaps, (len(x), None)]:
        w.add(x[at:s])
        if s < len(x):
            w.record_gap(lost, lost is not None, "counter_gap")
        at = s
    w.add_event({"sample": 500, "kind": "marker", "label": "левая, рука", "duration_s": 1.0})
    w.add_event({"sample": min(3000, len(x)), "kind": "segment_start", "label": "right"})
    w.close()
    return w.id


# ---------------------------------------------------------------- выгрузка нашей записи и чтение обратно
GAPS = [(1234, 777), (2000, None), (2500, 3)]
EV = [(500, 1.0, "левая, рука"), (3000, 0.0, "segment_start: right")]


def test_edf_export_keeps_counts_events_and_gaps_exactly():
    r = F.read_edf(FO.export_edf(_record(gaps=GAPS)))
    assert np.array_equal(r["data"], ADC) and r["fs"] == 500 and r["labels"] == NAMES
    assert r["events"] == EV and r["gaps"] == GAPS and r["plus"] == "EDF+D"
    assert "counts" in r["unit"] and "мкВ" not in r["unit"]


def test_edf_without_gaps_is_continuous_and_readable_as_plain_edf():
    f = FO.export_edf(_record())
    b = f.read_bytes()
    assert b[192:197] == b"EDF+C" and b[:8] == b"0       " and len(b) == int(b[184:192]) + int(b[236:244]) * 2 * sum(int(b[256 + 4 * 216 + 8 * i:][:8]) for i in range(4))
    assert F.read_edf(f)["gaps"] == [] and time.strftime("Startdate %d-NOV-2023", time.localtime(1.7e9)).encode() in b[:256]


def test_brainvision_and_bids_export_round_trip(tmp_path):
    sid = _record(gaps=GAPS)
    for name, path in (("bv", FO.export_brainvision(sid)), ("bids", FO.export_bids(sid))):
        with zipfile.ZipFile(path) as z:
            z.extractall(tmp_path / name)
            names = z.namelist()
        r = F.read_brainvision(next((tmp_path / name).rglob("*.vhdr")))
        assert np.array_equal(r["data"], ADC) and r["events"] == EV and r["gaps"] == GAPS and "counts" in r["unit"]
    assert {"dataset_description.json", "README", "participants.tsv", "sub-01/eeg/sub-01_task-recording_events.tsv"} <= set(names)
    side = json.loads((tmp_path / "bids/sub-01/eeg/sub-01_task-recording_eeg.json").read_text("utf-8"))
    assert side["SamplingFrequency"] == 500 and side["RecordingType"] == "discontinuous"
    ch = (tmp_path / "bids/sub-01/eeg/sub-01_task-recording_channels.tsv").read_text("utf-8")
    assert "C3\tEEG\tn/a" in ch and "V" not in ch.split("\n", 1)[1].replace("EEG", "")  # отсчёты АЦП не выданы за микровольты
    assert "raw ADC counts" in (tmp_path / "bids/README").read_text("utf-8")
    left = {f.name for f in storage._dir(sid).iterdir()}
    assert not [n for n in left if n.endswith((".vhdr", ".eeg", ".vmrk"))]
    ids = IM.import_bids_lite(str(tmp_path / "bids"), "назад", "own", "своя выгрузка")
    rd = storage.open_session(ids[0])
    assert rd.meta["source_kind"] == "dataset" and [g["sample"] for g in rd.gaps()] == [1234, 2000, 2500] and [e["sample"] for e in rd.events()] == [500, 3000]


def test_microvolt_recording_keeps_scale_and_synthetic_is_marked(tmp_path):
    x = (RNG.normal(size=(1700, 2)) * [20, 300]).astype(np.float32)
    sid = _record(x, unit="мкВ (синтетика)", dtype="float32", simulated=True)
    f = FO.export_edf(sid)
    r = F.read_edf(f)
    assert r["unit"] == "мкВ" and np.abs(r["data"] - x).max() < 0.02 and b"SYNTHETIC" in f.read_bytes()[:256]
    with zipfile.ZipFile(FO.export_brainvision(sid)) as z:
        z.extractall(tmp_path)
    r = F.read_brainvision(tmp_path / f"{sid}.vhdr")
    assert r["unit"] == "мкВ" and np.array_equal(r["data"], x)


@pytest.mark.parametrize("fs", [125, 250, 512, 160.5, 333.33])
def test_edf_rates(tmp_path, fs):
    x = RNG.normal(size=(1000, 2)) * 10
    FO.write_edf(tmp_path / "a.edf", x, fs, ["A", "B"])
    r = F.read_edf(tmp_path / "a.edf")
    assert r["data"].shape == x.shape and abs(r["fs"] - fs) / fs < 1e-5 and np.abs(r["data"] - x).max() < 0.01


def test_edf_random_gap_layouts(tmp_path):
    rng = np.random.default_rng(7)
    for _ in range(40):
        n = int(rng.integers(2, 900))
        x = rng.integers(0, 4096, (n, 2)).astype(np.uint16)
        g = [(int(s), None if rng.random() < 0.3 else int(rng.integers(1, 400))) for s in sorted(set(rng.integers(1, n, int(rng.integers(0, 6))).tolist()))]
        ev = sorted((int(s), 0.0, f"e{i}") for i, s in enumerate(rng.integers(0, n, 4)))
        FO.write_edf(tmp_path / "g.edf", x, 100, ["A", "B"], "counts", events=ev, gaps=g, adc_max=4095)
        r = F.read_edf(tmp_path / "g.edf")
        assert np.array_equal(r["data"], x) and r["gaps"] == g and sorted(r["events"]) == ev


# ---------------------------------------------------------------- чужие файлы
def _bdf(path, x, trig=None, dmax=8388607):
    """BDF с каналом Status, записи по секунде; x — целые (n, каналы)."""
    n, ch = x.shape
    fs, cols = 256, [*x.T, trig if trig is not None else np.zeros(n, int)]
    f = lambda s, w: str(s).encode().ljust(w)
    h = b"\xffBIOSEMI" + f("", 160) + f("01.01.20", 8) + f("00.00.00", 8) + f(256 * (ch + 2), 8) + f("24BIT", 44) + f(n // fs, 8) + f(1, 8) + f(ch + 1, 4)
    for w, v, last in ((16, [f"A{i + 1}" for i in range(ch)], "Status"), (80, [""] * ch, ""), (8, ["uV"] * ch, "Boolean"), (8, [-262144] * ch, -8388608), (8, [262144] * ch, 8388607), (8, [-8388608] * ch, -8388608),
                       (8, [dmax] * ch, 8388607), (80, [""] * ch, ""), (8, [fs] * ch, fs), (32, [""] * ch, "")):
        h += b"".join(f(q, w) for q in [*v, last])
    le = lambda a: (np.asarray(a).astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3]).tobytes()
    path.write_bytes(h + b"".join(le(c[r * fs:(r + 1) * fs]) for r in range(n // fs) for c in cols))


def test_bdf_24_bits_and_trigger_channel(tmp_path):
    x = RNG.integers(-8388608, 8388607, (1024, 2))
    x[0] = [-8388608, 8388607]
    t = np.full(1024, 0x10000)
    t[300:310] += 5
    t[600:] += 260
    _bdf(tmp_path / "a.bdf", x, t)
    r = F.read_edf(tmp_path / "a.bdf")
    want = (x + 8388608) * (524288 / 16777215) - 262144
    assert r["format"] == "bdf" and r["labels"] == ["A1", "A2"] and r["unit"] == "мкВ" and np.abs(r["data"] - want).max() < 0.05
    assert r["events"] == [(300, 0.0, "trigger 5"), (600, 0.0, "trigger 260")]


def _bv(folder, x, fmt="INT_16", way="MULTIPLEXED", res="0.5", unit="µV", big=False, data="a.eeg", enc="utf-8", extra=""):
    dt = (">" if big else "<") + {"INT_16": "i2", "IEEE_FLOAT_32": "f4", "INT_32": "i4"}[fmt]
    (folder / "a.eeg").write_bytes((x if way == "MULTIPLEXED" else x.T).astype(dt).tobytes())
    ch = "\n".join(f"Ch{i + 1}=E{i + 1},,{res},{unit}" for i in range(x.shape[1]))
    (folder / "a.vhdr").write_bytes(f"""Brain Vision Data Exchange Header File Version 1.0
[Common Infos]
DataFile={data}
MarkerFile=a.vmrk
DataFormat=BINARY
DataOrientation={way}
NumberOfChannels={x.shape[1]}
SamplingInterval=4000
[Binary Infos]
BinaryFormat={fmt}
UseBigEndianOrder={'YES' if big else 'NO'}
[Channel Infos]
{ch}
{extra}
[Comment]
any = text [ here
[Channel Infos]
""".encode(enc))
    (folder / "a.vmrk").write_text("Brain Vision Data Exchange Marker File, Version 1.0\n[Common Infos]\nDataFile=a.eeg\n[Marker Infos]\nMk1=New Segment,,1,1,0,20200101000000000000\n"
                                   "Mk2=Stimulus,S  1,11,1,0\nMk3=New Segment,,50,1,0\nMk4=Comment,a\\1b,60,25,0\n", "utf-8")
    return folder / "a.vhdr"


@pytest.mark.parametrize("fmt,way,big", [("INT_16", "MULTIPLEXED", False), ("INT_16", "VECTORIZED", True), ("IEEE_FLOAT_32", "VECTORIZED", False), ("INT_32", "MULTIPLEXED", False)])
def test_brainvision_layouts(tmp_path, fmt, way, big):
    x = RNG.integers(-3000, 3000, (100, 3))
    r = F.read_brainvision(_bv(tmp_path, x, fmt, way, big=big))
    assert np.allclose(r["data"], x * 0.5) and r["fs"] == 250 and r["unit"] == "мкВ" and r["gaps"] == [(49, None)]
    assert r["events"] == [(10, 0.0, "S  1"), (59, 0.1, "a,b")]


def test_brainvision_units_and_old_encoding(tmp_path):
    x = RNG.integers(-3000, 3000, (100, 2))
    assert np.allclose(F.read_brainvision(_bv(tmp_path, x, unit="mV", res="1"))["data"], x * 1000.0)
    assert F.read_brainvision(_bv(tmp_path, x, enc="cp1252"))["unit"] == "мкВ"
    assert "мкВ" not in F.read_brainvision(_bv(tmp_path, x, unit="C"))["unit"]


@pytest.mark.parametrize("name", ["../a.eeg", "C:\\Windows\\win.ini", "/etc/passwd", "sub/a.eeg", ""])
def test_header_cannot_point_outside_its_folder(tmp_path, name):
    (tmp_path / "in").mkdir()
    (tmp_path / "a.eeg").write_bytes(b"\0" * 1000)
    with pytest.raises(F.ImportErrorEEG, match="за пределы"):
        F.read_brainvision(_bv(tmp_path / "in", np.zeros((100, 2)), data=name))


def _set(path, x, **over):
    n, ch = x.shape
    ev = np.array([(11.0, 5.0, "left"), (50.5, 40.0, "boundary")], dtype=[("latency", "O"), ("duration", "O"), ("type", "O")])
    loc = np.array([(f"E{i}",) for i in range(ch)], dtype=[("labels", "O")])
    savemat(path, {"EEG": {"nbchan": ch, "pnts": n, "trials": 1, "srate": 100.0, "data": x.T.astype(np.float32), "chanlocs": loc, "event": ev, **over}}, do_compression=True)


def test_eeglab_inside_and_fdt(tmp_path):
    x = RNG.normal(size=(100, 3)).astype(np.float32)
    _set(tmp_path / "a.set", x)
    r = F.read_eeglab(tmp_path / "a.set")
    assert np.array_equal(r["data"], x) and r["labels"] == ["E0", "E1", "E2"] and r["unit"] == "единицы не указаны"
    assert r["events"] == [(10, 0.05, "left")] and r["gaps"] == [(50, 40)]
    x.tofile(tmp_path / "b.fdt")
    _set(tmp_path / "b.set", x, data="b.fdt")
    assert np.array_equal(F.read_eeglab(tmp_path / "b.set")["data"], x)
    _set(tmp_path / "c.set", x, data="../b.fdt")
    with pytest.raises(F.ImportErrorEEG, match="за пределы"):
        F.read_eeglab(tmp_path / "c.set")
    _set(tmp_path / "d.set", x, pnts=10 ** 9)
    with pytest.raises(F.ImportErrorEEG, match="большая"):
        F.read_eeglab(tmp_path / "d.set")
    bomb = zlib.compress(struct.pack("<II", 14, 0xFFFFFF00) + b"\0" * 1000)
    (tmp_path / "e.set").write_bytes(b"MATLAB 5.0".ljust(124) + b"\x00\x01IM" + struct.pack("<II", 15, len(bomb)) + bomb)
    with pytest.raises(F.ImportErrorEEG, match="большая"):
        F.read_eeglab(tmp_path / "e.set")


def _xdf(path, x, t, units=("microvolts",) * 2, marks=(), every=True):
    def chunk(tag, body):
        return b"\x04" + struct.pack("<I", len(body) + 2) + struct.pack("<H", tag) + body
    chans = "".join(f"<channel><label>C{i}</label><unit>{u}</unit></channel>" for i, u in enumerate(units))
    head = lambda sid, typ, ch, fs, fmt, desc: chunk(2, struct.pack("<I", sid) + f"<?xml version='1.0'?><info><name>{typ}</name><type>{typ}</type><channel_count>{ch}</channel_count><nominal_srate>{fs}</nominal_srate>"
                                                     f"<channel_format>{fmt}</channel_format><desc><channels>{desc}</channels></desc></info>".encode())
    body = b"".join((b"\x08" + struct.pack("<d", a) if every or not i else b"\x00") + r.astype("<f4").tobytes() for i, (a, r) in enumerate(zip(t, x)))
    m = b"".join(b"\x08" + struct.pack("<d", a) + b"\x01" + bytes([len(s.encode())]) + s.encode() for a, s in marks)
    path.write_bytes(b"XDF:" + chunk(1, b"<?xml version='1.0'?><info/>") + head(1, "EEG", 2, 100, "float32", chans) + head(2, "Markers", 1, 0, "string", "")
                     + chunk(3, struct.pack("<I", 1) + b"\x04" + struct.pack("<I", len(x)) + body) + (chunk(3, struct.pack("<I", 2) + b"\x01" + bytes([len(marks)]) + m) if marks else b"")
                     + chunk(4, struct.pack("<Idd", 1, 5.0, 100.0)) + chunk(4, struct.pack("<Idd", 2, 5.0, 100.0)))


@pytest.mark.parametrize("every", [True, False])
def test_xdf_stream_markers_and_gap(tmp_path, every):
    x, t = RNG.normal(size=(200, 2)).astype(np.float32), 5 + np.arange(200) / 100
    if every:
        t[120:] += 3
    _xdf(tmp_path / "a.xdf", x, t, marks=[(5.5, "старт"), (900.0, "вне записи")], every=every)
    r = F.read_xdf(tmp_path / "a.xdf")
    assert np.array_equal(r["data"], x) and r["labels"] == ["C0", "C1"] and r["unit"] == "мкВ" and r["fs"] == 100
    assert r["events"] == [(50, 0.0, "старт")] and r["gaps"] == ([(120, None)] if every else [])
    _xdf(tmp_path / "b.xdf", x, t, units=("", ""))
    assert F.read_xdf(tmp_path / "b.xdf")["unit"] == "единицы не указаны"


# ---------------------------------------------------------------- таблицы
def test_csv_columns_units_time_and_decimal_comma(tmp_path):
    p = tmp_path / "a.csv"
    p.write_text("time;Fz;note;Channel5;marker\n" + "\n".join(f"{(i + (30 if i >= 50 else 0)) / 250:.4f};{i},5;x;{i * 2},0;{'go' if i == 7 else ''}".replace(".", ",") for i in range(100)), "utf-8")
    r = F.read_csv(p, unit="mv", columns="C3=2, C4=Channel5")
    assert r["fs"] == 250 and r["labels"] == ["C3", "C4"] and r["unit"] == "мкВ" and r["data"][3].tolist() == [3500, 6000]
    assert r["events"] == [(7, 0.0, "go")] and r["gaps"] == [(50, 30)]
    assert F.read_csv(p, columns="2")["unit"] == "единицы не указаны"
    for col, why in (("C3=9", "нет столбца"), ("C3=zz", "нет столбца"), ("C3=note", "нечисловое")):
        with pytest.raises(F.ImportErrorEEG, match=why):
            F.read_csv(p, columns=col)


def test_csv_without_header_needs_rate_and_counts_stay_counts(tmp_path):
    p = tmp_path / "a.csv"
    np.savetxt(p, ADC[:50], delimiter=",", fmt="%d")
    with pytest.raises(F.ImportErrorEEG, match="частоту"):
        F.read_csv(p)
    r = F.read_csv(p, 500, "counts")
    assert np.array_equal(r["data"], ADC[:50]) and r["unit"] == "отсчёты АЦП" and r["labels"] == ["Ch1", "Ch2", "Ch3"]
    p.write_text("a,b\n1,2\n3\n", "utf-8")
    with pytest.raises(F.ImportErrorEEG, match="число столбцов"):
        F.read_csv(p, 250)


def test_own_csv_export_reads_back_with_its_unit():
    r = F.read_csv(storage.export_csv(_record()), 500)
    assert np.array_equal(r["data"], ADC) and r["unit"] == "отсч. АЦП" and r["labels"] == ["Channel1", "Channel2", "Channel3"]


# ---------------------------------------------------------------- испорченные файлы
def _samples(tmp_path):
    x = RNG.normal(size=(300, 2)) * 10
    out = []
    FO.write_edf(tmp_path / "f.edf", x, 100, ["A", "B"], events=[(5, 0, "e")], gaps=[(50, 20)])
    _bdf(tmp_path / "f.bdf", RNG.integers(-99, 99, (512, 2)))
    _bv(tmp_path, RNG.integers(-99, 99, (100, 2)))
    _set(tmp_path / "f.set", x)
    _xdf(tmp_path / "f.xdf", x, 5 + np.arange(300) / 100, marks=[(5.5, "m")])
    for n in ("f.edf", "f.bdf", "a.vhdr", "a.vmrk", "f.set", "f.xdf"):
        out.append((tmp_path / n, tmp_path / n.replace(".vmrk", ".vhdr")))
    return out


def test_damaged_files_never_crash(tmp_path):
    """Случайная порча: либо файл читается, либо понятный отказ. Другое исключение или зависание — дефект."""
    rng, seen = np.random.default_rng(3), 0
    for f, opened in _samples(tmp_path):
        good = f.read_bytes()
        F.read_any(opened)
        for k in range(60):  # каждый переписанный файл Windows проверяет при открытии: время уходит туда, а не в разбор
            b = bytearray(good)
            if k % 3 == 0:
                b = b[:int(rng.integers(0, len(b)))]
            else:
                for i in rng.integers(0, min(len(b), 1200 if k % 3 == 1 else len(b)), int(rng.integers(1, 6))):
                    b[i] = int(rng.choice([0, 32, 45, 57, 255, int(rng.integers(0, 256))]))
            f.write_bytes(bytes(b))
            try:
                r = F.read_any(opened)
                assert np.isfinite(r["data"]).all() and all(0 <= e[0] <= len(r["data"]) for e in r["events"]) and all(0 < g[0] < len(r["data"]) for g in r["gaps"])
            except F.ImportErrorEEG:
                seen += 1
        f.write_bytes(good)
    assert seen > 40


def test_huge_declared_sizes_are_refused_before_allocation(tmp_path, monkeypatch):
    f = tmp_path / "a.edf"
    FO.write_edf(f, RNG.normal(size=(300, 2)), 100, ["A", "B"])
    b = bytearray(f.read_bytes())
    b[236:244] = b"99999999"
    f.write_bytes(bytes(b))
    with pytest.raises(F.ImportErrorEEG, match="обрезан"):
        F.read_edf(f)
    monkeypatch.setattr(F, "MAX_BYTES", 100)
    with pytest.raises(F.ImportErrorEEG, match="больше"):
        F.read_edf(f)
    with pytest.raises(F.ImportErrorEEG, match="не поддерживается"):
        F.read_any(tmp_path / "a.exe")
    with pytest.raises(F.ImportErrorEEG, match="не найден"):
        F.read_any(tmp_path / "no.edf")


# ---------------------------------------------------------------- через API
def test_import_and_export_api(tmp_path):
    from eeg_studio.app import create_app
    sid = _record(gaps=GAPS)
    with TestClient(create_app(port=8765, kill_switch=False, token="TESTTOKEN"), base_url="http://127.0.0.1:8765", headers={"X-EEG-Token": "TESTTOKEN"}) as c:
        r = c.get(f"/api/sessions/{sid}/export?format=edf")
        assert r.status_code == 200 and "edf" in r.headers["content-disposition"]
        (tmp_path / "x.edf").write_bytes(r.content)
        for k in ("brainvision", "bids"):
            assert c.get(f"/api/sessions/{sid}/export?format={k}").content[:2] == b"PK"
        assert c.get("/api/sessions/nope/export?format=edf").status_code == 404
        q = {"path": str(tmp_path / "x.edf"), "license": "own", "source": "своя запись"}
        new = c.post("/api/import/file", json=q)
        assert new.status_code == 200
        m = storage.open_session(new.json()["id"])
        assert m.meta["source_kind"] == "dataset" and m.meta["title"] == "x" and profiles.profile_owns_session(new.json()["id"])
        assert [(g["sample"], g["lost"], g["certain"]) for g in m.gaps()] == [(1234, 777, True), (2000, None, False), (2500, 3, True)] and m.segment_bounds() == [1234, 2000, 2500]
        assert all(e["label_source"] == "dataset_annotation" for e in m.events()) and np.array_equal(m.read(), ADC)
        assert c.post("/api/import/file", json={**q, "license": ""}).status_code == 400
        (tmp_path / "t.csv").write_text("a,b\n" + "1,2\n" * 50, "utf-8")
        t = {**q, "path": str(tmp_path / "t.csv")}
        assert c.post("/api/import/csv", json=t).status_code == 400
        ok = c.post("/api/import/csv", json={**t, "fs": 250, "unit": "uv", "columns": "C3=1"})
        assert ok.status_code == 200 and storage.open_session(ok.json()["id"]).meta["positions"] == ["C3"]
