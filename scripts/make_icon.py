"""Генерация иконки приложения (assets/eeg-studio.ico) без внешних библиотек: тёмный квадрат и волна."""
from __future__ import annotations

import math
import struct
import zlib
from pathlib import Path


def render(size: int) -> bytes:
    ss = 4  # суперсэмплинг
    n = size * ss
    px = [[(0, 0, 0, 0)] * n for _ in range(n)]
    rad = n * 0.22

    def inside(x, y):
        cx = min(max(x, rad), n - rad); cy = min(max(y, rad), n - rad)
        return (x - cx) ** 2 + (y - cy) ** 2 <= rad ** 2

    pts = []
    for i in range(0, 201):
        t = i / 200
        x = n * (0.14 + 0.72 * t)
        y = n * (0.5 - 0.22 * math.sin(t * math.pi * 4.2) * math.sin(t * math.pi) ** 0.6)
        pts.append((x, y))
    width = n * 0.055
    for y in range(n):
        for x in range(n):
            if not inside(x, y):
                continue
            bg = (14, 16, 19, 255)
            px[y][x] = bg
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        steps = int(max(abs(x1 - x0), abs(y1 - y0)) * 2) + 1
        for s in range(steps + 1):
            cx = x0 + (x1 - x0) * s / steps; cy = y0 + (y1 - y0) * s / steps
            for dy in range(-int(width), int(width) + 1):
                for dx in range(-int(width), int(width) + 1):
                    if dx * dx + dy * dy <= width * width:
                        xx, yy = int(cx + dx), int(cy + dy)
                        if 0 <= xx < n and 0 <= yy < n and px[yy][xx][3]:
                            t = min(1.0, max(0.0, (cx - n * 0.14) / (n * 0.72)))
                            px[yy][xx] = (int(94 + 70 * t), int(234 - 80 * t), int(212 + 30 * t), 255)
    raw = bytearray()
    for y in range(size):
        raw.append(0)
        for x in range(size):
            r = g = b = a = 0
            for j in range(ss):
                for i in range(ss):
                    p = px[y * ss + j][x * ss + i]
                    r += p[0] * p[3]; g += p[1] * p[3]; b += p[2] * p[3]; a += p[3]
            if a:
                raw += bytes((r // a, g // a, b // a, a // (ss * ss)))
            else:
                raw += bytes((0, 0, 0, 0))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 6, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(bytes(raw), 9)) + chunk(b"IEND", b""))


def main() -> None:
    out = Path(__file__).resolve().parent.parent / "assets" / "eeg-studio.ico"
    out.parent.mkdir(exist_ok=True)
    sizes = [16, 32, 48, 64, 128, 256]
    imgs = [render(s) for s in sizes]
    head = struct.pack("<HHH", 0, 1, len(sizes))
    off = 6 + 16 * len(sizes)
    entries = b""
    for s, im in zip(sizes, imgs):
        entries += struct.pack("<BBBBHHII", s % 256, s % 256, 0, 0, 1, 32, len(im), off)
        off += len(im)
    out.write_bytes(head + entries + b"".join(imgs))
    print("icon:", out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
