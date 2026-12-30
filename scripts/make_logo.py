"""Логотип и картинка для ссылок. Та же волна, что у значка программы (scripts/make_icon.py), и шесть точек электродов.

    python scripts/make_logo.py            assets/logo.svg, assets/logo-mono.svg
    python scripts/make_logo.py --png      ещё PNG через установленный Chrome: assets/icons/logo-*.png и docs/img/social-preview.png (1280×640)

Мелкие размеры (16–64) остаются за assets/eeg-studio.ico: точки там неразличимы."""
from __future__ import annotations

import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
A = ROOT / "assets"
CHROME = [Path(p) / "Google/Chrome/Application/chrome.exe" for p in ("C:/Program Files", "C:/Program Files (x86)")]


def wave(t: float) -> tuple[float, float]:
    """Точка волны в квадрате 256×256, формула значка."""
    return 256 * (0.14 + 0.72 * t), 256 * (0.42 - 0.20 * math.sin(t * math.pi * 4.2) * math.sin(t * math.pi) ** 0.6)


def mark(line: str, dots: str) -> str:
    path = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in (wave(i / 80) for i in range(81)))
    pts = "".join(f'<circle cx="{256 * (0.17 + 0.132 * i):.1f}" cy="204" r="9" fill="{dots}"/>' for i in range(6))
    return f'<path d="{path}" fill="none" stroke="{line}" stroke-width="22" stroke-linecap="round" stroke-linejoin="round"/>{pts}'


GRAD = '<defs><linearGradient id="g" gradientUnits="userSpaceOnUse" x1="36" y1="0" x2="220" y2="0"><stop offset="0" stop-color="#5eead4"/><stop offset="1" stop-color="#a49af2"/></linearGradient></defs>'
LOGO = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" role="img" aria-label="EEG Studio">{GRAD}<rect width="256" height="256" rx="56" fill="#0e1013"/>{mark("url(#g)", "url(#g)")}</svg>\n'
MONO = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 256 256" role="img" aria-label="EEG Studio">{mark("currentColor", "currentColor")}</svg>\n'
SOCIAL = f"""<!doctype html><meta charset="utf-8"><style>*{{margin:0}}body{{width:1280px;height:640px;background:#0e1013;color:#f2f4f7;font-family:"Segoe UI",sans-serif;overflow:hidden}}
svg{{position:absolute;left:66px;top:64px;width:216px;height:216px}}h1{{position:absolute;left:96px;top:312px;font-size:92px;font-weight:600;letter-spacing:-2px;line-height:1}}
p{{position:absolute;left:100px;top:432px;font-size:36px;line-height:1.35;color:#b4bcc8;width:1040px}}</style>{LOGO}<h1>EEG Studio</h1><p>A local EEG and brain-computer interface lab.<br>Guided experiments. Models are tested on new recordings.</p>"""


def shot(html: str, w: int, h: int, out: Path) -> None:
    exe = next((c for c in CHROME if c.exists()), None)
    if not exe:
        raise SystemExit("нужен Google Chrome")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="eeg-logo-", ignore_cleanup_errors=True) as t:
        page = Path(t) / "p.html"
        page.write_text(html, "utf-8")
        subprocess.run([str(exe), "--headless=new", "--mute-audio", "--disable-gpu", "--hide-scrollbars", "--default-background-color=00000000", f"--user-data-dir={t}/profile",
                        f"--window-size={w},{h}", f"--screenshot={out}", page.as_uri()], check=True, capture_output=True, timeout=90)


def main() -> None:
    A.mkdir(exist_ok=True)
    (A / "logo.svg").write_text(LOGO, "utf-8", newline="\n")
    (A / "logo-mono.svg").write_text(MONO, "utf-8", newline="\n")
    if "--png" in sys.argv:
        from PIL import Image
        with tempfile.TemporaryDirectory(prefix="eeg-logo-") as t:
            big = Path(t) / "1024.png"  # окно Chrome меньше ~500 точек обрезается, поэтому размеры получаются уменьшением
            shot(f"<style>*{{margin:0}}svg{{display:block;width:1024px;height:1024px}}</style>{LOGO}", 1024, 1024, big)
            (A / "icons").mkdir(exist_ok=True)
            with Image.open(big) as im:
                for s in (128, 192, 256, 512):
                    im.convert("RGBA").resize((s, s), Image.LANCZOS).save(A / "icons" / f"logo-{s}.png", optimize=True)
        shot(SOCIAL, 1280, 640, ROOT / "docs" / "img" / "social-preview.png")


if __name__ == "__main__":
    main()
