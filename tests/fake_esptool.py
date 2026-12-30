"""Подставная программа записи: «плата» — папка из FAKE_BOARD (flash.bin, port, mode.json). Вывод повторяет esptool 5.7.0. Настоящие порты не открываются."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

D = Path(os.environ["FAKE_BOARD"])
MODE = json.loads((D / "mode.json").read_text("utf-8"))
args = sys.argv[1:]
assert args[:2] == ["--chip", "esp32c6"] and args[2] == "--port"
cmd, rest = args[4], args[5:]
with open(D / "calls.txt", "a", encoding="utf-8") as f:
    f.write(" ".join([cmd, *rest]) + "\n")


def die(t, code=2):
    print("\nERROR: A fatal error occurred: " + t, flush=True)
    sys.exit(code)


print("esptool v5.7.0\nSerial port COM77:", flush=True)
if MODE.get("busy"):
    die("Could not open COM77, the port is busy or doesn't exist.\n(could not open port 'COM77': PermissionError(13, 'Access is denied.', None, 5))")
if MODE.get("boot"):
    die("Failed to connect to ESP32-C6: No serial data received.")
if MODE.get("chip"):
    die(f"This chip is {MODE['chip']}, not ESP32-C6. Wrong chip argument?")
mac = MODE.get("mac", ":".join("02 00 00 00 00 01".split()))
print(f"Connected to ESP32-C6 on COM77:\nChip type:          ESP32-C6FH4 (QFN32) (revision {MODE.get('rev', 'v0.2')})\nMAC:                {mac[:8]}:ff:fe:{mac[9:]}\nBASE MAC:           {mac}\nMAC_EXT:            ff:fe\n")
flash = D / "flash.bin"
if cmd == "flash-id":
    print("Flash Memory Information:\nManufacturer: 68\nDevice: 4016\nDetected flash size: " + MODE.get("size", "4MB"))
elif cmd == "get-security-info":
    print("Security Information:\nSecure Boot: " + ("Enabled" if MODE.get("secure") else "Disabled") + "\nFlash Encryption: Disabled")
elif cmd == "read-flash":
    for i in range(0, 101, 20):
        print(f"Reading from {i:#010x} [====>   ] {i:5.1f}% {i}kB/4.00MB", flush=True)
        time.sleep(MODE.get("slow", 0))
    Path(rest[2]).write_bytes(flash.read_bytes()[: MODE.get("short")])
elif cmd == "write-flash":
    img, old = Path(rest[-1]).read_bytes(), flash.read_bytes()
    assert rest[:-2] == ["--flash-mode", "keep", "--flash-freq", "keep", "--flash-size", "keep"] and rest[-2] == "0"
    if MODE.get("unplug"):
        half = 0x10000 + 200  # программа оборвана посередине
        flash.write_bytes(img[:half] + b"\xff" * (len(img) - half))
        print("Writing at 0x00080000 [=>      ]  12.5% 1kB/8kB", flush=True)
        (D / "port").unlink()
        die("Write timeout")
    time.sleep(MODE.get("slow", 0))
    if MODE.get("bad_write"):
        flash.write_bytes(img[:-1] + b"\x00")
        die("MD5 of file does not match data in flash!")
    flash.write_bytes(img)
    print(f"Writing at 0x00400000 [========] 100.0%\nWrote {len(img)} bytes\nHash of data verified.", flush=True)
else:
    raise SystemExit(f"неизвестная команда {cmd}")
