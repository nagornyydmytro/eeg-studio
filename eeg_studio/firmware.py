"""Прошивка платы NPG Lite по кабелю: узнать, что стоит, снять копию, записать официальную сборку, вернуть прежнюю.

Память платы меняет только write(), и только после явного подтверждения человека. Правила:
- сборка и программа записи берутся с официальных страниц выпусков; размер и SHA-256 закреплены здесь, другой файл не запускается и не пишется;
- микросхема и объём памяти модель не доказывают: официальная сборка пишется только на плату, в памяти которой стоит известная программа
  NPG Lite, и только на проверенной ревизии микросхемы; иначе можно лишь вернуть плате её собственную копию;
- перед записью нужна копия памяти именно этой платы (адрес сверяется ещё раз непосредственно перед записью);
- плата с включённой защитой (Secure Boot, шифрование памяти) не прошивается: вернуть её было бы нельзя;
- начатая и не подтверждённая запись запоминается на диске: после обрыва кабеля или закрытия студии мастер предлагает повторить её или вернуть копию.

Сборки в комплект студии не входят. Chords-Arduino-Firmware: GPL-3.0, разрешает распространение вместе с исходным кодом; esptool: GPL-2.0-or-later,
запускается отдельной программой. Обе скачиваются с источника после нажатия кнопки. Порядок проверен на настоящей плате вручную 23.12.2026
(docs/HARDWARE_CAPABILITIES.md); сам мастер на настоящей плате не проверялся."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from fastapi import Request

from . import config, hwcheck, maintenance, prep
from .recfmt import atomic_write_json

log = logging.getLogger("eeg.firmware")

FLASH = 0x400000  # память NPG Lite: 4 МБ
APP = 0x10000  # начало программы в таблице разделов этих сборок
_REL = "https://github.com/upsidedownlabs/Chords-Arduino-Firmware/releases/download/v1.0.0/"
OFFICIAL = {"id": "chords-ble-1.0.0", "title": "Chords 1.0.0, Bluetooth", "file": "Chords-NPG-LITE-BLE-ESP32C6.merged.bin", "url": _REL + "Chords-NPG-LITE-BLE-ESP32C6.merged.bin",
            "size": FLASH, "sha256": "970e98afe6c299e16a82964bc4a52305ed8a879ca10ad2c2992bc8a6182d35fc",
            "page": "https://github.com/upsidedownlabs/Chords-Arduino-Firmware/releases/tag/v1.0.0", "licence": "GPL-3.0", "author": "Upside Down Labs"}
TOOL = {"title": "esptool 5.7.0", "file": "esptool-v5.7.0-windows-amd64.zip", "url": "https://github.com/espressif/esptool/releases/download/v5.7.0/esptool-v5.7.0-windows-amd64.zip",
        "size": 64863105, "sha256": "c97911246149141eab535b3a6dd5367cd3c16ba17098bce27ac6af780708c9e9",
        "member": "esptool-windows-amd64/esptool.exe", "exe": "esptool-5.7.0.exe", "exe_sha256": "a98579b64ff42147e43dabfdcdc17fe9ae697d78af0eed129cf8bc016ac31916",
        "page": "https://github.com/espressif/esptool/releases/tag/v5.7.0", "licence": "GPL-2.0-or-later", "author": "Espressif"}
HOSTS = ("github.com", "githubusercontent.com")
# Проверенная ревизия: на ней снята заводская программа и проверено восстановление (docs/HARDWARE_CAPABILITIES.md). Ревизия печатной платы программно не читается.
CHIPS = ("ESP32-C6FH4 (QFN32) (revision v0.2)",)
# Программа узнаётся по контрольной сумме внутри её образа: три файла выпуска v1.0.0 для NPG Lite и заводская программа с платы владельца.
# Только эти программы подтверждают, что перед нами NPG Lite.
KNOWN = {"e524d55f7356d6c029bc587efb7bfda92fa97b3aba472ab28a72749cc1dd8ad7": ("Chords 1.0.0, Bluetooth", True),
         "cfb407316dd899b516075055649a08b5c62f50a61e39fc6b0046b5981957033e": ("Chords 1.0.0, USB", False),
         "e42bcb8467d43c4347d3ad1a6d2cbf86cbcb222d7c8ce862aa1fe073ef6168a8": ("Chords 1.0.0, Wi-Fi", False),
         "86f8b87b1c870a2b47a268902669ad2d1ea1e4593f578b6891b666ac04280f47": ("Заводская программа NPG Lite", False)}
CONFIRM = {"no_electrodes": "На теле нет электродов, провода вынуты из гнёзд", "board": "Кабелем подключена именно плата NPG Lite",
           "replace": "Программа на плате будет заменена. До конца записи кабель не трогать"}
STALL_S = 180.0  # столько молчит только зависшая программа: стирание 4 МБ занимает меньше минуты

ERRORS = {
    "no_board": ("Плата не найдена", "Подключите плату кабелем USB и включите её. Кабель должен передавать данные, а не только заряжать."),
    "many": ("Подключено несколько плат", "Оставьте на кабеле одну."),
    "busy": ("Порт занят другой программой", "Закройте Chords-Web, NPG Lite Flasher и Arduino IDE и повторите."),
    "boot": ("Плата не отвечает на запрос", "Удерживая кнопку BOOT на плате, нажмите и отпустите RESET, затем отпустите BOOT и повторите."),
    "unplugged": ("Связь по кабелю прервалась", "Подключите плату снова, лучше другим кабелем и прямо к компьютеру, без разветвителя, и повторите."),
    "chip": ("Это не плата NPG Lite", "У подключённого устройства другая микросхема. Запись на него запрещена."),
    "protected": ("Память платы защищена", "На плате включена защита от чтения или подмены программы. Копию снять нельзя, поэтому студия её не прошивает."),
    "model": ("Модель платы не подтверждена", "Официальная сборка записывается только на NPG Lite, которую студия узнала по программе и ревизии микросхемы. Запись не начиналась."),
    "other_board": ("Подключена другая плата", "Копия снята с другой платы. Сначала нажмите «Проверить плату»."),
    "verify": ("Записанное не совпало с файлом", "Повторите запись. Если это случится снова, смените кабель."),
    "download": ("Файл не скачался", "Проверьте интернет и повторите."),
    "checksum": ("Файл не совпал с официальным", "Скачанное удалено, запись не начиналась. Повторите позже."),
    "backup": ("Копия повреждена или удалена", "Нажмите «Проверить плату», чтобы снять новую."),
    "disk": ("На диске мало места", "Нужно около 200 МБ."),
    "stalled": ("Программа записи перестала отвечать", "Отсоедините кабель, подключите его снова и повторите."),
    "stopped": ("Остановлено", "Память платы не менялась."),
    "tool": ("Программа записи завершилась с ошибкой", "Подробности в журнале data/firmware/last.log."),
}


class Fault(Exception):
    def __init__(self, code: str):
        super().__init__(code)
        self.code = code


# ---------------------------------------------------------------- разбор памяти и ответов esptool
def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def identify(img: bytes) -> dict:
    """Какая программа в памяти: по контрольной сумме образа. Непохожее на целую программу честно называется неизвестным."""
    try:
        if img[APP] != 0xE9 or not 1 <= img[APP + 1] <= 16:
            return {"title": "Программы на плате нет", "ok": False, "known": False}
        p = APP + 24
        for _ in range(img[APP + 1]):
            p += 8 + struct.unpack_from("<I", img, p + 4)[0]
        end = APP + (p - APP + 16) // 16 * 16
        digest = img[end:end + 32]
        if end + 32 > len(img) or hashlib.sha256(img[APP:end]).digest() != digest:
            return {"title": "Программа на плате повреждена", "ok": False, "known": False}
    except (IndexError, struct.error):
        return {"title": "Программа на плате повреждена", "ok": False, "known": False}
    title, ok = KNOWN.get(digest.hex(), ("Другая программа", False))
    return {"title": title, "ok": ok, "known": digest.hex() in KNOWN}


def parse_board(text: str) -> dict:
    """Ответ flash-id: микросхема, адрес, объём памяти."""
    chip = re.search(r"^Chip type:\s*(.+?)\s*$", text, re.M)
    # у ESP32-C6 «MAC» — восемь байт с одинаковой для всех вставкой ff:fe, собственный адрес платы стоит в «BASE MAC»
    mac = re.search(r"^BASE MAC:\s*((?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2})\s*$", text, re.M) or re.search(r"^MAC:\s*((?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2})\s*$", text, re.M)
    size = re.search(r"^Detected flash size:\s*(\w+)", text, re.M)
    if not (chip and mac and size):
        raise Fault("tool")
    if not chip[1].startswith("ESP32-C6") or size[1] != "4MB":
        raise Fault("chip")
    return {"chip": chip[1], "mac": mac[1].lower()}


def protected(text: str) -> bool:
    """Защита считается выключенной, только если esptool сказал это прямо."""
    return not (re.search(r"Secure Boot:\s*Disabled", text) and re.search(r"Flash Encryption:\s*Disabled", text))


def fault_of(text: str, port_alive: bool) -> str:
    t = text.lower()
    if "is not esp32-c6" in t or "wrong --chip" in t or "wrong chip" in t:
        return "chip"
    if "secure download mode" in t:
        return "protected"
    if "md5 of file does not match" in t or "verification failed" in t:
        return "verify"
    if not port_alive or "filenotfounderror" in t:
        return "unplugged"
    if "could not open" in t or "port is busy" in t:
        return "busy"
    if "failed to connect" in t or "no serial data received" in t:
        return "boot"
    if any(k in t for k in ("stopped responding", "lost connection", "serialexception", "clearcommerror", "writefile failed", "readfile failed", "device disconnected", "write timeout", "a serial exception", "digest mismatch", "corrupt data")):
        return "unplugged"
    return "tool"


# ---------------------------------------------------------------- ход работы
class Firmware:
    def __init__(self, hub):
        self.hub = hub
        self.job: dict | None = None
        self.error: str | None = None
        self.board: dict | None = None  # что показала последняя проверка: {mac, chip, fw, backup}
        self.done: dict | None = None  # чем закончилась последняя запись
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.tool: list[str] | None = None  # в тестах — подставная программа записи

    ports = staticmethod(prep.board_ports)

    @property
    def dir(self) -> Path:
        return config.DATA_DIR / "firmware"

    @property
    def writing(self) -> bool:
        return bool(self.job and self.job["kind"] == "write")

    # ---- состояние на диске
    def _state(self) -> dict:
        try:
            d = json.loads((self.dir / "state.json").read_text("utf-8"))
            return d if isinstance(d, dict) and isinstance(d.get("boards"), dict) else {"boards": {}}
        except (OSError, ValueError):
            return {"boards": {}}

    def _save(self, mac: str, **kw) -> None:
        s = self._state()
        s["boards"][mac] = {**s["boards"].get(mac, {}), **kw}
        s["last"] = mac
        atomic_write_json(self.dir / "state.json", s)

    def backups(self) -> list[dict]:
        out = []
        for p in sorted((self.dir / "backups").glob("*.json"), reverse=True):
            try:
                d = json.loads(p.read_text("utf-8"))
                if p.with_suffix(".bin").stat().st_size == FLASH:
                    out.append({"id": p.stem, **{k: str(d[k]) for k in ("mac", "sha256", "title", "saved")}})
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return out

    def _backup(self, bid: str) -> tuple[Path, dict]:
        b = next((b for b in self.backups() if b["id"] == bid), None)  # только имя из списка: чужой путь не передать
        if b is None or sha256(p := self.dir / "backups" / f"{bid}.bin") != b["sha256"]:
            raise Fault("backup")
        return p, b

    def ready(self) -> bool:
        t = self.dir / TOOL["exe"]
        b = self.dir / OFFICIAL["file"]
        return (self.tool is not None or t.is_file()) and b.is_file() and b.stat().st_size == OFFICIAL["size"]

    def public(self) -> dict:
        s, ports = self._state(), self.ports()
        mac = self.board["mac"] if self.board else s.get("last")
        st = s["boards"].get(mac) or {}
        dirty = None if self.writing else st.get("dirty")
        tail = lambda m: m[-5:].upper()  # последние знаки адреса — как в имени платы по Bluetooth
        err = None if self.error is None else {"code": self.error, "title": ERRORS[self.error][0], "help": ERRORS[self.error][1]}
        return {"supported": sys.platform == "win32" or self.tool is not None, "ports": ports or [], "ready": self.ready(), "job": self.job, "error": err, "done": self.done,
                "board": self.board and {"name": tail(self.board["mac"]), "chip": self.board["chip"], "fw": self.board["fw"], "backup": self.board["backup"], "npg": self.board["npg"]},
                "interrupted": {"name": tail(mac), "backup": st.get("backup"), "npg": bool(st.get("npg"))} if dirty else None,
                "backups": [{"id": b["id"], "name": tail(b["mac"]), "title": b["title"], "saved": b["saved"], "same": b["mac"] == mac} for b in self.backups()],
                "official": {k: OFFICIAL[k] for k in ("title", "page", "licence", "author", "sha256")}, "tool": {k: TOOL[k] for k in ("title", "page", "licence", "author")},
                "download_mb": round((OFFICIAL["size"] + TOOL["size"]) / 1e6), "confirm": [{"id": k, "text": t} for k, t in CONFIRM.items()]}

    # ---- запуск
    def _begin(self, kind: str, work) -> None:
        if not self.public()["supported"]:
            raise RuntimeError("мастер прошивки пока работает только в Windows")
        if self.hub.on_board:
            raise RuntimeError("сначала отключите плату: кнопка «Отключить плату» наверху")
        if (r := maintenance.busy_reason(self.hub)):
            raise RuntimeError(r)
        if kind != "fetch" and not self.ready():
            raise ValueError("сначала скачайте программу платы и средство записи")
        with self._lock:
            if self.job:
                raise RuntimeError("дождитесь конца текущего шага")
            self.job = {"kind": kind, "step": "", "pct": None}
        self.error, self.done = None, None
        self._stop.clear()

        def run():
            hwcheck.keep_awake(True)
            try:
                self.dir.mkdir(parents=True, exist_ok=True)
                work()
            except Fault as e:
                self.error = e.code
            except Exception:
                log.exception("прошивка: шаг %s", kind)
                self.error = "tool"
            finally:
                hwcheck.keep_awake(False)
                self.job = None
        threading.Thread(target=run, daemon=False, name="firmware").start()  # не daemon: закрытие студии дожидается конца записи

    def _step(self, step: str, pct: float | None = None) -> None:
        if self.job:
            self.job = {**self.job, "step": step, "pct": pct}

    def stop(self) -> None:
        if self.writing:
            raise RuntimeError("запись прерывать нельзя: дождитесь конца")
        self._stop.set()

    # ---- скачивание
    def _fetch(self, item: dict, dst: Path, done: int, total: int) -> None:
        tmp = dst.with_name(dst.name + ".part")
        h, n = hashlib.sha256(), 0
        try:
            with urllib.request.urlopen(urllib.request.Request(item["url"], headers={"User-Agent": "eeg-studio"}), timeout=30) as r, open(tmp, "wb") as f:
                host = urllib.parse.urlsplit(r.url)
                if host.scheme != "https" or not any(host.hostname == x or str(host.hostname).endswith("." + x) for x in HOSTS):
                    raise Fault("checksum")
                while b := r.read(1 << 18):
                    if self._stop.is_set():
                        raise Fault("stopped")
                    n += len(b)
                    if n > item["size"]:
                        raise Fault("checksum")
                    h.update(b)
                    f.write(b)
                    self._step("download", round(100 * (done + n) / total, 1))
            if n < item["size"]:
                raise Fault("download")
            if h.hexdigest() != item["sha256"]:
                raise Fault("checksum")
            os.replace(tmp, dst)
        except OSError as e:  # URLError и обрыв связи тоже сюда
            log.warning("прошивка: %s не скачан: %s", item["file"], e)
            raise Fault("download") from e
        finally:
            tmp.unlink(missing_ok=True)

    def fetch(self) -> None:
        def work():
            if shutil.disk_usage(self.dir).free < 200e6:
                raise Fault("disk")
            total = OFFICIAL["size"] + TOOL["size"]
            self._step("download", 0)
            self._fetch(OFFICIAL, self.dir / OFFICIAL["file"], 0, total)
            z = self.dir / TOOL["file"]
            try:
                self._fetch(TOOL, z, OFFICIAL["size"], total)
                tmp = self.dir / (TOOL["exe"] + ".part")
                with zipfile.ZipFile(z) as f, f.open(TOOL["member"]) as src, open(tmp, "wb") as out:
                    shutil.copyfileobj(src, out)
                if sha256(tmp) != TOOL["exe_sha256"]:
                    tmp.unlink()
                    raise Fault("checksum")
                os.replace(tmp, self.dir / TOOL["exe"])
            finally:
                z.unlink(missing_ok=True)
        self._begin("fetch", work)

    # ---- esptool
    def _port(self, wait: float = 0.0) -> str:
        end = time.monotonic() + wait  # после перезагрузки плата заново появляется в системе
        while not (p := self.ports() or []) and time.monotonic() < end:
            time.sleep(0.3)
        if len(p) != 1:
            raise Fault("many" if p else "unplugged" if wait else "no_board")
        return p[0]

    def _run(self, *args: str, step: str, wait: float = 10.0) -> str:
        """Один вызов esptool. Вывод идёт в файл, а не в канал: если студия закроется, запись на плату дойдёт до конца."""
        exe = self.tool
        if exe is None:
            p = self.dir / TOOL["exe"]
            if not p.is_file() or sha256(p) != TOOL["exe_sha256"]:  # проверяется при каждом запуске: это исполняемый файл
                p.unlink(missing_ok=True)
                raise Fault("checksum")
            exe = [str(p)]
        port, out = self._port(wait), self.dir / "last.log"
        self._step(step)
        with open(out, "wb") as f:
            proc = subprocess.Popen([*exe, "--chip", "esp32c6", "--port", port, *args], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                    env={**os.environ, "PYTHONIOENCODING": "utf-8", "NO_COLOR": "1"}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        size, moved, fault = 0, time.monotonic(), None
        while proc.poll() is None:
            time.sleep(0.2)
            if (n := out.stat().st_size) != size:
                size, moved = n, time.monotonic()
                with open(out, "rb") as f:
                    f.seek(max(0, n - 600))
                    p = re.findall(rb"(\d{1,3}(?:\.\d)?)%", f.read())
                if p:
                    self._step(step, min(100.0, float(p[-1])))
            if time.monotonic() - moved > STALL_S:
                fault = "stalled"
            elif self._stop.is_set() and not self.writing:
                fault = "stopped"
            if fault:
                proc.kill()
                proc.wait()
                raise Fault(fault)
        text = out.read_bytes().decode("utf-8", "replace")
        if proc.returncode:
            log.warning("прошивка: esptool %s, код %s", args[0], proc.returncode)
            time.sleep(0.5)  # системе нужно мгновение, чтобы убрать порт вынутой платы
            raise Fault(fault_of(text, port in (self.ports() or [])))
        return text

    # ---- проверка с копией
    def check(self) -> None:
        def work():
            self.board = None
            b = parse_board(self._run("flash-id", step="ask", wait=0.0))
            st = self._state()["boards"].get(b["mac"], {})
            if st.get("dirty"):  # в памяти недописанная программа: прежняя копия остаётся главной
                self.board = {**b, "fw": {"title": "Запись не закончена", "ok": False, "known": False}, "backup": st["backup"], "npg": bool(st.get("npg")) and b["chip"] in CHIPS}
                self._save(b["mac"])
                return
            if protected(self._run("get-security-info", step="ask")):
                raise Fault("protected")
            if shutil.disk_usage(self.dir).free < 200e6:
                raise Fault("disk")
            tmp = self.dir / "read.part"
            try:
                self._run("read-flash", "0", str(FLASH), str(tmp), step="read")  # esptool сам сверяет прочитанное с суммой, посчитанной платой
                img = tmp.read_bytes()
                if len(img) != FLASH:
                    raise Fault("tool")
                fw, digest = identify(img), hashlib.sha256(img).hexdigest()
                bid = next((x["id"] for x in self.backups() if x["mac"] == b["mac"] and x["sha256"] == digest), None)
                if bid is None:
                    d = self.dir / "backups"
                    d.mkdir(exist_ok=True)
                    bid = f"{time.strftime('%Y%m%d-%H%M%S')}-{b['mac'][-5:].replace(':', '')}"
                    os.replace(tmp, d / f"{bid}.bin")
                    atomic_write_json(d / f"{bid}.json", {"mac": b["mac"], "chip": b["chip"], "sha256": digest, "title": fw["title"], "saved": time.strftime("%Y-%m-%d %H:%M")})
            finally:
                tmp.unlink(missing_ok=True)
            self._backup(bid)  # копия перечитана с диска
            npg = fw["known"] and b["chip"] in CHIPS
            self._save(b["mac"], backup=bid, npg=npg)
            self.board = {**b, "fw": fw, "backup": bid, "npg": npg}
        self._begin("check", work)

    # ---- запись
    def write(self, target: str, confirm: dict) -> None:
        """target: 'official' или id копии этой же платы."""
        if any(confirm.get(k) is not True for k in CONFIRM):
            raise ValueError("подтвердите все пункты")
        s = self._state()
        mac = self.board["mac"] if self.board else s.get("last")
        st = s["boards"].get(mac) or {}
        if not st.get("backup") or not (self.board or st.get("dirty")):
            raise ValueError("сначала проверьте плату: при проверке сохраняется копия её памяти")
        if target == "official" and not st.get("npg"):
            raise ValueError("модель платы не подтверждена: официальную сборку на неё записывать нельзя")

        def work():
            self._step("ask")
            self._backup(st["backup"])  # путь назад проверяется до записи
            if target == "official":
                img, title = self.dir / OFFICIAL["file"], OFFICIAL["title"]
                if not img.is_file() or sha256(img) != OFFICIAL["sha256"]:
                    img.unlink(missing_ok=True)
                    raise Fault("checksum")
            else:
                img, b = self._backup(target)
                title = b["title"]
                if b["mac"] != mac:
                    raise Fault("other_board")
            now = parse_board(self._run("flash-id", step="ask", wait=0.0))
            if now["mac"] != mac:
                raise Fault("other_board")
            if target == "official" and now["chip"] not in CHIPS:
                raise Fault("model")
            self._save(mac, dirty=target)
            text = self._run("write-flash", "--flash-mode", "keep", "--flash-freq", "keep", "--flash-size", "keep", "0", str(img), step="write")
            if "Hash of data verified" not in text:
                raise Fault("verify")
            self._save(mac, dirty=None)
            self.board, self.done = None, {"title": title, "ok": target == "official" or title in {t for t, ok in KNOWN.values() if ok}}
        self._begin("write", work)


def register(app, hub, body, bad) -> None:
    fw = hub.firmware

    def _do(fn, *a):
        try:
            fn(*a)
        except ValueError as e:
            bad(str(e)[:1].upper() + str(e)[1:])
        except RuntimeError as e:
            bad(str(e)[:1].upper() + str(e)[1:], 409)
        return fw.public()

    @app.get("/api/firmware")
    def firmware_state():
        return fw.public()

    @app.post("/api/firmware/fetch")
    async def firmware_fetch():
        return _do(fw.fetch)

    @app.post("/api/firmware/check")
    async def firmware_check():
        return _do(fw.check)

    @app.post("/api/firmware/stop")
    async def firmware_stop():
        return _do(fw.stop)

    @app.post("/api/firmware/write")
    async def firmware_write(request: Request):
        d = await body(request)
        c = d.get("confirm")
        return _do(fw.write, str(d.get("target", "")), c if isinstance(c, dict) else {})
