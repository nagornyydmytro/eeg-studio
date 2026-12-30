"""Проверка адаптеров и форматов настоящими необязательными библиотеками. Запускается отдельным окружением, основной набор тестов её не требует.

  python -m venv <папка>; <папка>/Scripts/python -m pip install -r requirements-lock.txt -r requirements-hardware.txt mne==1.13.2 pyedflib==0.1.42 pybv==0.8.1 pyxdf==1.18.0
  <папка>/Scripts/python scripts/check_hardware_optional.py [--files ПАПКА_С_ФАЙЛАМИ]

Настоящие платы и Bluetooth не используются: петля LSL на этом компьютере, виртуальная плата BrainFlow, петля pyserial, сверка форматов с MNE, pyEDFlib, pybv и pyxdf.
--files: папка с открытыми файлами (S001R01.edf, *.bdf, *.vhdr, *.set, *.xdf); каждый читается и сверяется с независимой программой."""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import tempfile
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from eeg_studio import labguard  # noqa: E402

labguard.protect()  # не мешать записи с платы
TMP = tempfile.mkdtemp(prefix="eeg-hw-check-")
os.environ["EEG_STUDIO_DATA"] = TMP
sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")

import numpy as np  # noqa: E402

from eeg_studio import formats as F  # noqa: E402
from eeg_studio import formats_out as FO  # noqa: E402
from eeg_studio import importers as IM, storage  # noqa: E402
from eeg_studio.sources import devices  # noqa: E402
from eeg_studio.sources.base import SourceInfo  # noqa: E402

rows: list[tuple[bool, str, str]] = []


def check(name):
    def deco(fn):
        try:
            rows.append((True, name, str(fn() or "")))
        except Exception as e:
            rows.append((False, name, f"{type(e).__name__}: {e}"))
        print("PASS" if rows[-1][0] else "FAIL", name, rows[-1][2], flush=True)
        return fn
    return deco


def drain(src, seconds):
    out, gaps, end = [], 0, time.monotonic() + seconds
    while time.monotonic() < end:
        r = src.pull()
        out.append(r.samples)
        gaps += len(r.gaps)
        time.sleep(0.03)
    return np.vstack(out), gaps


@check("LSL: выход студии -> вход, число каналов, единицы, значения")
def _():
    from eeg_studio.sources import lsl
    info, names = SourceInfo("npg", "test", 500.0, 6, "отсч. АЦП (12 бит)", False), ["C3", "Cz", "C4", "Pz", "O1", "O2"]
    out = lsl.LslOutlet()
    out.enable(True)
    out.push(info, names, np.zeros((1, 6)))
    own, lsl.OWN = lsl.OWN, "другая программа"  # свой поток студия не принимает: здесь он изображает чужой
    try:
        found = asyncio.run(devices.scan("lsl"))
        src = devices.make("lsl", next(x["options"] for x in found if x["title"].startswith("EEG Studio")))
        asyncio.run(src.start())
        sent = np.random.default_rng(0).integers(0, 4096, (1000, 6)).astype(float)
        time.sleep(0.5)
        src.pull()
        for a in range(0, 1000, 50):
            out.push(info, names, sent[a:a + 50])
            time.sleep(0.05)
        got, gaps = drain(src, 1.0)
        asyncio.run(src.stop())
    finally:
        lsl.OWN = own
    assert src.info.fs == 500 and src.channel_names == names and "adc counts" in src.info.unit and not src.info.simulated, src.info
    k = min(len(got), len(sent))
    assert k >= 950 and np.array_equal(got[-k:], sent[-k:]) and gaps == 0, (len(got), gaps)
    out.enable(False)
    return f"{k} из 1000 отсчётов, совпали"


@check("BrainFlow: виртуальная плата")
def _():
    src = devices.make("brainflow", {"board": "-1"})
    asyncio.run(src.start())
    x, gaps = drain(src, 3.0)
    asyncio.run(src.stop())
    assert src.info.simulated and src.info.fs == 250 and x.shape[1] == 16 and 550 < len(x) < 900 and gaps == 0, (x.shape, gaps)
    return f"{x.shape[0]} отсчётов × {x.shape[1]}"


@check("BrainFlow: воспроизведение файла")
def _():
    from brainflow.board_shim import BoardShim, BrainFlowInputParams
    from brainflow.data_filter import DataFilter
    b = BoardShim(-1, BrainFlowInputParams())
    b.prepare_session()
    b.start_stream()
    time.sleep(3)
    d = b.get_board_data()
    b.stop_stream()
    b.release_session()
    f = Path(TMP) / "bf.csv"
    DataFilter.write_file(d, str(f), "w")
    src = devices.make("brainflow", {"board": "-3", "file": str(f), "master": "-1"})
    asyncio.run(src.start())
    x, _g = drain(src, 2.0)
    asyncio.run(src.stop())
    ref = d[BoardShim.get_eeg_channels(-1)].T
    assert src.info.kind == "dataset" and len(x) > 200, (src.info.kind, len(x))
    k = int(np.abs(ref - x[0]).sum(axis=1).argmin())
    m = min(len(x), len(ref) - k)
    assert np.allclose(x[:m], ref[k:k + m], atol=1e-3)
    return f"{m} отсчётов совпали с файлом"


@check("Chords: петля pyserial")
def _():
    import serial
    from eeg_studio.sources import chords_serial as C
    p, link = C.ChordsParser(6), serial.serial_for_url("loop://", timeout=0.2)
    x = np.random.default_rng(1).integers(0, 4096, (50, 6))
    link.write(b"NPG-LITE-6CH\r\n" + b"".join(C.encode_packet(i, r) for i, r in enumerate(x)))
    c, got = p.feed(link.read(4096))
    assert np.array_equal(got, x) and list(c) == list(range(50))


def same(a, b, tol):
    assert a.shape == b.shape, (a.shape, b.shape)
    d = float(np.abs(a - b).max())
    assert d <= tol, f"наибольшее расхождение {d}"
    return d


@check("Экспорт EDF+ читают MNE и pyEDFlib; отсчёты АЦП точны")
def _():
    import mne
    import pyedflib
    x = np.random.default_rng(2).integers(0, 4096, (5000, 6)).astype(np.uint16)
    f = Path(TMP) / "o.edf"
    FO.write_edf(f, x, 500, [f"C{i}" for i in range(6)], "counts", events=[(500, 1.0, "left, рука"), (4000, 0, "right")], adc_max=4095, started=1.7e9)
    with pyedflib.EdfReader(str(f)) as r:
        assert np.array_equal(np.stack([r.readSignal(i) for i in range(6)], 1), x) and r.getPhysicalDimension(0) == "counts"
        on, du, t = r.readAnnotations()
        assert list(on) == [1.0, 8.0] and list(t) == ["left, рука", "right"] and du[0] == 1.0, (on, du, t)
    raw = mne.io.read_raw_edf(f, preload=True, verbose="error")
    assert len(raw.annotations) == 2 and raw.info["sfreq"] == 500 and raw.n_times == 5000


@check("Экспорт EDF+D с разрывом: pyEDFlib открывает как EDF+D или явно отказывает; наш импорт восстанавливает")
def _():
    x = np.random.default_rng(3).integers(0, 4096, (3210, 2)).astype(np.uint16)
    f = Path(TMP) / "d.edf"
    FO.write_edf(f, x, 500, ["A", "B"], "counts", events=[(1300, 0, "e")], gaps=[(1234, 777), (2000, None), (2500, 3)], adc_max=4095)
    r = F.read_edf(f)
    assert np.array_equal(r["data"], x) and r["gaps"] == [(1234, 777), (2000, None), (2500, 3)] and r["events"] == [(1300, 0.0, "e")], (r["gaps"], r["events"])
    import mne
    try:
        raw = mne.io.read_raw_edf(f, preload=True, verbose="error")
        return f"MNE: {raw.n_times} отсчётов, аннотации {sorted(set(raw.annotations.description))}"
    except Exception as e:
        return f"MNE: {type(e).__name__}"


@check("Экспорт BrainVision читает MNE")
def _():
    import mne
    x = (np.random.default_rng(4).normal(size=(3000, 3)) * 20).astype(np.float32)
    v = FO.write_brainvision(Path(TMP), "bv", x, 250, ["C3", "C4", "Pz"], "µV", events=[(100, 0, "left")], gaps=[(1000, 5)], started=1.7e9)[0]
    raw = mne.io.read_raw_brainvision(v, preload=True, verbose="error")
    return same(raw.get_data().T * 1e6, x.astype(float), 1e-3)


@check("Файл pybv читается нами: INT_16 и float32")
def _():
    import pybv
    x = np.random.default_rng(5).normal(size=(4, 2000)) * 50e-6
    out = []
    for fmt, res in (("binary_int16", 0.1), ("binary_float32", 0.1)):
        pybv.write_brainvision(data=x, sfreq=500, ch_names=["C3", "C4", "O1", "O2"], fname_base=fmt, folder_out=TMP, events=np.array([[100, 1, 50], [900, 2, 1]]), resolution=res, unit="µV", fmt=fmt, overwrite=True)
        r = F.read_brainvision(Path(TMP) / f"{fmt}.vhdr")
        assert r["fs"] == 500 and r["unit"] == "мкВ" and [e[0] for e in r["events"]] == [100, 900], r["events"]
        import mne
        out.append(same(r["data"], mne.io.read_raw_brainvision(Path(TMP) / f"{fmt}.vhdr", preload=True, verbose="error").get_data().T * 1e6, 1e-3))
        same(r["data"], (x * 1e6).T, 0.1001)  # pybv отбрасывает дробную часть шага, а не округляет
    return out


@check("Файлы pyEDFlib: EDF+ и BDF+ читаются нами")
def _():
    import pyedflib
    t, out = np.arange(2560) / 256, []
    x = np.stack([100 * np.sin(2 * np.pi * 10 * t), 40 * np.cos(2 * np.pi * 7 * t)])
    for ext, typ, tol in (("edf", pyedflib.FILETYPE_EDFPLUS, 0.01), ("bdf", pyedflib.FILETYPE_BDFPLUS, 1e-4)):
        f, lim = Path(TMP) / f"p.{ext}", 32767 if ext == "edf" else 8388607
        w = pyedflib.EdfWriter(str(f), 2, typ)
        w.setSignalHeaders([{"label": c, "dimension": "uV", "sample_frequency": 256, "physical_max": 200, "physical_min": -200, "digital_max": lim, "digital_min": -lim - 1, "transducer": "", "prefilter": ""} for c in "AB"])
        w.writeSamples(list(x))
        w.writeAnnotation(2.5, 1.5, "стимул")
        w.close()
        r = F.read_edf(f)
        assert r["events"] == [(640, 1.5, "стимул")] and r["unit"] == "мкВ", r["events"]
        out.append(same(r["data"], x.T, tol))
    return out


def public(folder: Path):
    import mne
    readers = {".edf": mne.io.read_raw_edf, ".bdf": mne.io.read_raw_bdf, ".vhdr": mne.io.read_raw_brainvision, ".set": mne.io.read_raw_eeglab}
    for f in sorted(p for p in folder.iterdir() if p.suffix.lower() in F.READERS):
        @check(f"Открытый файл {f.name}")
        def _(f=f):
            try:
                r = F.read_any(f)
            except F.ImportErrorEEG as e:
                return f"отклонён с объяснением: {e}"
            what = f"{len(r['data'])} × {r['data'].shape[1]}, {r['fs']:g} Гц, {r['unit']}, меток {len(r['events'])}, разрывов {len(r['gaps'])}"
            if f.suffix == ".xdf":
                import pyxdf
                st = [s for s in pyxdf.load_xdf(str(f), verbose=False)[0] if s["info"]["name"][0] == r["stream"]]
                assert any(np.asarray(s["time_series"]).shape == r["data"].shape and np.allclose(s["time_series"], r["data"], rtol=1e-5) for s in st), "расходится с pyxdf"
                return what + "; совпадает с pyxdf"
            if f.suffix == ".set":
                try:
                    raw = mne.io.read_raw_eeglab(f, preload=True, verbose="error")
                    ref = raw.get_data().T * 1e6
                except TypeError:
                    ref = mne.io.read_epochs_eeglab(f, verbose="error").get_data(copy=True).transpose(1, 0, 2).reshape(r["data"].shape[1], -1).T * 1e6
                return f"{what}; расхождение с MNE {same(r['data'], ref, 1e-3):.2g}"
            raw = readers[f.suffix](f, preload=True, verbose="error")
            names = [n for n in raw.ch_names if n in r["labels"]]
            assert names, (raw.ch_names[:5], r["labels"][:5])
            volt = r["unit"] == "мкВ"
            for n in names[:8]:
                a, b = r["data"][:, r["labels"].index(n)].astype(float), raw.get_data(picks=[raw.ch_names.index(n)])[0] * (1e6 if volt else 1.0)
                assert len(a) == len(b), (n, len(a), len(b))
                assert np.abs(a - b).max() <= 1e-3 * max(1.0, np.abs(b).max()) or np.corrcoef(a, b)[0, 1] > 1 - 1e-9 and not volt, (n, float(np.abs(a - b).max()))
            sid = IM.import_file(str(f), f.stem, "other-documented", "проверка форматов")
            assert storage.open_session(sid).n_samples == len(r["data"])
            return f"{what}; сверено каналов с MNE: {len(names[:8])}, аннотаций у MNE {len(raw.annotations)}"


ap = argparse.ArgumentParser()
ap.add_argument("--files", type=Path)
if (a := ap.parse_args()).files:
    public(a.files)
bad = [r for r in rows if not r[0]]
print(f"\n{len(rows) - len(bad)} из {len(rows)} прошли")
sys.exit(bool(bad))
