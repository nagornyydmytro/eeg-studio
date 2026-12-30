"""P5: реестр изображений (ассетов), растеризация процедурных стимулов, разбиения без утечек.

Ассет: собственный файл (PNG/JPEG, с лицензией) или процедурный стимул (спецификация из stimuli.py). У каждого есть sha256 пикселей,
dHash для поиска почти-дубликатов (группа дублей), идентичность (identity) и категория. Разбиения train/test делаются ЦЕЛЫМИ
группами идентичностей (или категорий), поэтому один и тот же объект/дубликат не попадает в обе части.
Файлы не отправляются во внешние сервисы; метаданные лицензий хранятся локально и не подменяются."""
from __future__ import annotations

import hashlib
import io
import json
import random
import re
import time
import uuid

import numpy as np

from . import config, stimuli

LICENSES = {"own": "собственное изображение", "cc0": "CC0", "cc-by": "CC BY", "cc-by-sa": "CC BY-SA", "public-domain": "общественное достояние",
            "procedural": "процедурное (создано программой)"}
MAX_BYTES = 8 * 1024 * 1024
MAX_SIDE = 512
NEAR_DUP_BITS = 6
_ID = re.compile(r"^[a-z0-9]{8,32}$")
_NAME = re.compile(r"^[0-9A-Za-zА-Яа-яЁё .,_()\-]{1,60}$")


class AssetError(ValueError):
    pass


def _dir():
    d = config.PROFILE_DIR / "assets"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _index() -> dict:
    p = _dir() / "index.json"
    return json.loads(p.read_text("utf-8")) if p.exists() else {"assets": {}}


def _save(ix: dict) -> None:
    p = _dir() / "index.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(ix, ensure_ascii=False), "utf-8")
    tmp.replace(p)


def dhash(gray: np.ndarray) -> int:
    """64-битный dHash по сетке 9x8 (усреднение блоков)."""
    h, w = gray.shape
    ys = np.linspace(0, h, 9).astype(int)
    xs = np.linspace(0, w, 10).astype(int)
    g = np.array([[gray[ys[i]:max(ys[i + 1], ys[i] + 1), xs[j]:max(xs[j + 1], xs[j] + 1)].mean() for j in range(9)] for i in range(8)])
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _ham(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def render_procedural(spec: str, size: int = 64) -> np.ndarray:
    """Растр (size,size,3) float [0,1] процедурного визуального стимула. Детерминирован."""
    from PIL import Image, ImageDraw, ImageFont
    s = stimuli.validate(spec)
    if s.audio:
        raise AssetError("звуковой стимул не имеет изображения")
    p = s.params
    img = Image.new("RGB", (size, size), (128, 128, 128))
    d = ImageDraw.Draw(img)
    c = size / 2
    fg = (235, 235, 235)
    k = s.kind
    if k == "patch":
        lum = float(p.get("lum", 0.5))
        if "hue" in p:
            import colorsys
            r, g, b = colorsys.hls_to_rgb(float(p["hue"]) / 360, 0.35 + 0.25 * lum, 0.75)
            col = (int(r * 255), int(g * 255), int(b * 255))
        else:
            col = (int(lum * 255),) * 3
        h = float(p.get("size", 0.3)) * size / 2
        d.rectangle([c - h, c - h, c + h, c + h], fill=col)
    elif k == "grating":
        con, sf, ori = float(p.get("con", 0.8)), float(p.get("sf", 2)), np.deg2rad(float(p.get("ori", 0)))
        yy, xx = np.mgrid[0:size, 0:size] / size - 0.5
        phase = (xx * np.cos(ori) + yy * np.sin(ori)) * sf * 2 * np.pi
        v = 0.5 + 0.5 * con * np.sign(np.sin(phase)) * 0.5
        mask = (xx ** 2 + yy ** 2) < 0.4 ** 2
        a = np.where(mask, v, 0.5)
        return np.repeat(a[..., None], 3, axis=2).astype(np.float32)
    elif k == "shape":
        sz = float(p.get("size", 0.3)) * size
        x0, y0 = c + float(p.get("x", 0)) * size, c + float(p.get("y", 0)) * size
        kind = p.get("k", "circle")
        if kind == "circle":
            d.ellipse([x0 - sz / 2, y0 - sz / 2, x0 + sz / 2, y0 + sz / 2], outline=fg, width=2)
        elif kind == "square":
            d.rectangle([x0 - sz / 2, y0 - sz / 2, x0 + sz / 2, y0 + sz / 2], outline=fg, width=2)
        elif kind == "triangle":
            d.polygon([(x0, y0 - sz / 2), (x0 + sz / 2, y0 + sz / 2), (x0 - sz / 2, y0 + sz / 2)], outline=fg)
        elif kind == "cross":
            d.line([x0 - sz / 2, y0, x0 + sz / 2, y0], fill=fg, width=2); d.line([x0, y0 - sz / 2, x0, y0 + sz / 2], fill=fg, width=2)
        else:
            d.line([x0 - sz / 2, y0 + sz / 2, x0 + sz / 2, y0 - sz / 2], fill=fg, width=2)
    elif k in ("word", "speech"):
        d.text((4, c - 6), p.get("t", ""), fill=fg, font=ImageFont.load_default())
    elif k == "motion":
        dx, dy = {"left": (-1, 0), "right": (1, 0), "up": (0, -1), "down": (0, 1)}[p["dir"]]
        hx, hy = c + dx * 12, c + dy * 12
        d.ellipse([hx - 4, hy - 4, hx + 4, hy + 4], fill=fg)
        d.line([c - dx * 20, c - dy * 20, c + dx * 20, c + dy * 20], fill=fg, width=1)  # след движения: направление различимо в растре
    elif k == "face":
        sd = int(p.get("seed", 1))
        rng = random.Random(sd)
        d.ellipse([c - 18 - sd % 3 * 2, c - 22, c + 18 + sd % 3 * 2, c + 22], outline=fg)
        e = 8 + sd % 3 * 2
        d.ellipse([c - e - 2, c - 8, c - e + 2, c - 4], fill=fg); d.ellipse([c + e - 2, c - 8, c + e + 2, c - 4], fill=fg)
        d.line([c - 6 - sd % 4 * 2, c + 12, c + 6 + sd % 4 * 2, c + 12], fill=fg)
        d.line([c, c - 2, c, c + 4 + rng.randint(0, 4)], fill=fg)
    else:  # scene, obj, animal: простые различимые схемы по ключу
        key = p.get("k", "")
        rng = random.Random(hashlib.sha256((k + key).encode()).digest())
        for _ in range(4):
            x1, y1 = rng.randint(4, size - 20), rng.randint(4, size - 20)
            d.rectangle([x1, y1, x1 + rng.randint(8, 24), y1 + rng.randint(8, 24)], outline=fg) if rng.random() < 0.5 else d.ellipse([x1, y1, x1 + rng.randint(8, 24), y1 + rng.randint(8, 24)], outline=fg)
    return (np.asarray(img, dtype=np.float32) / 255.0)


def _features_hash(arr: np.ndarray) -> tuple[str, int]:
    """sha256 цветных пикселей 64x64 (цвета различаются) и dHash серого изображения."""
    gray = arr.mean(2) if arr.ndim == 3 else arr
    small = (np.clip(arr, 0, 1) * 255).astype(np.uint8)
    return hashlib.sha256(small.tobytes()).hexdigest(), dhash(gray)


def _thumb(arr: np.ndarray) -> list[int]:
    g = arr.mean(2) if arr.ndim == 3 else arr
    h, w = g.shape
    t = g.reshape(16, h // 16, 16, w // 16).mean((1, 3))
    return [int(v) for v in np.clip(t * 255, 0, 255).ravel()]


def _entry(name, license_, category, identity, kind, spec, sha, dh, ix, source, thumb) -> dict:
    aid = uuid.uuid4().hex[:12]
    group = aid
    if kind == "file":  # почти-дубликат: близкий dHash И близкие пиксели 16x16 (dHash один не различает плоские изображения)
        for o in ix["assets"].values():
            if o["kind"] == "file" and _ham(int(o["dhash"], 16), dh) <= NEAR_DUP_BITS and \
                    float(np.mean(np.abs(np.array(o["thumb"]) - np.array(thumb)))) < 8.0:
                group = o["dup_group"]
                break
    return {"id": aid, "name": name, "license": license_, "category": category, "identity": identity or aid, "kind": kind, "spec": spec, "sha256": sha,
            "dhash": f"{dh:016x}", "thumb": thumb, "dup_group": group, "created": time.time(), "source": source}


def register_file(data: bytes, name: str, license_: str, category: str, identity: str | None = None) -> dict:
    from PIL import Image
    if license_ not in LICENSES or license_ == "procedural":
        raise AssetError("укажите лицензию: " + ", ".join(k for k in LICENSES if k != "procedural"))
    if not _NAME.match(name or ""):
        raise AssetError("имя: до 60 букв, цифр и знаков .,_()-")
    if not _NAME.match(category or ""):
        raise AssetError("категория: до 60 букв, цифр и знаков .,_()-")
    if identity is not None and not _NAME.match(identity):
        raise AssetError("идентичность: до 60 букв, цифр и знаков .,_()-")
    if not data or len(data) > MAX_BYTES:
        raise AssetError("размер файла: до 8 МБ")
    try:
        im = Image.open(io.BytesIO(data))
        im.load()
        if im.format not in ("PNG", "JPEG"):
            raise AssetError("поддерживаются PNG и JPEG")
        im = im.convert("RGB")
    except AssetError:
        raise
    except Exception:
        raise AssetError("файл не является изображением")
    if max(im.size) > MAX_SIDE:
        im.thumbnail((MAX_SIDE, MAX_SIDE))
    arr = np.asarray(im.resize((64, 64)), dtype=np.float32) / 255.0
    sha, dh = _features_hash(arr)
    ix = _index()
    if any(o["sha256"] == sha for o in ix["assets"].values()):
        raise AssetError("такое изображение уже есть в реестре")
    e = _entry(name, license_, category, identity, "file", None, sha, dh, ix, "user", _thumb(arr))
    buf = io.BytesIO()
    im.save(buf, "PNG")  # перекодирование убирает метаданные (EXIF)
    (_dir() / f"{e['id']}.png").write_bytes(buf.getvalue())
    ix["assets"][e["id"]] = e
    _save(ix)
    return e


def register_procedural(spec: str, name: str | None = None, category: str | None = None, identity: str | None = None) -> dict:
    s = stimuli.validate(spec)
    arr = render_procedural(spec)
    sha, dh = _features_hash(arr)
    ix = _index()
    for o in ix["assets"].values():
        if o["spec"] == spec:
            return o
    e = _entry(name or spec, "procedural", category or s.kind, identity or spec, "procedural", spec, sha, dh, ix, "builtin", _thumb(arr))
    ix["assets"][e["id"]] = e
    _save(ix)
    return e


def list_assets() -> list[dict]:
    return sorted(_index()["assets"].values(), key=lambda a: a["created"])


def get(aid: str) -> dict:
    a = _index()["assets"].get(aid) if _ID.match(aid or "") else None
    if not a:
        raise KeyError(aid)
    return a


def delete(aid: str) -> None:
    ix = _index()
    a = ix["assets"].pop(aid, None)
    if a is None:
        raise KeyError(aid)
    f = _dir() / f"{aid}.png"
    if f.exists():
        f.unlink()
    _save(ix)


def pixels(a: dict, size: int = 64) -> np.ndarray:
    if a["kind"] == "procedural":
        return render_procedural(a["spec"], size)
    from PIL import Image
    return np.asarray(Image.open(_dir() / f"{a['id']}.png").convert("RGB").resize((size, size)), dtype=np.float32) / 255.0


def file_path(aid: str):
    a = get(aid)
    if a["kind"] != "file":
        raise KeyError(aid)
    return _dir() / f"{a['id']}.png"


# ---------------------------------------------------------------- разбиения
def split(assets: list[dict], mode: str = "unseen_identity", test_frac: float = 0.3, seed: int = 0) -> dict:
    """Разбиение целыми группами. unseen_identity: идентичность и группа дублей целиком в одной части; unseen_category: категория целиком."""
    if mode not in ("unseen_identity", "unseen_category"):
        raise AssetError("режим: unseen_identity или unseen_category")
    if len(assets) < 4:
        raise AssetError("для разбиения нужно не меньше 4 ассетов")
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a in assets:  # объединяем идентичности и группы дублей транзитивно
        find("i:" + a["identity"]); parent[find("i:" + a["identity"])] = find("d:" + a["dup_group"])
    key = (lambda a: find("i:" + a["identity"])) if mode == "unseen_identity" else (lambda a: "c:" + a["category"])
    groups: dict = {}
    for a in assets:
        groups.setdefault(key(a), []).append(a["id"])
    if len(groups) < 2:
        raise AssetError("недостаточно разных групп для разбиения без утечки")
    ks = sorted(groups)
    random.Random(seed).shuffle(ks)
    n_test = max(1, min(len(ks) - 1, round(len(ks) * test_frac)))
    test_keys = set(ks[:n_test])
    test = [i for k in ks[:n_test] for i in groups[k]]
    train = [i for k in ks[n_test:] for i in groups[k]]
    return {"mode": mode, "train": train, "test": test, "seed": seed, "n_groups": len(groups), "leaks": leaks(assets, train, test)}


def leaks(assets: list[dict], train: list[str], test: list[str]) -> list[str]:
    by = {a["id"]: a for a in assets}
    out = []
    tr, te = [by[i] for i in train if i in by], [by[i] for i in test if i in by]
    for fld, label in (("identity", "идентичность"), ("dup_group", "дубликат"), ("sha256", "идентичный файл")):
        both = {a[fld] for a in tr} & {a[fld] for a in te}
        if both:
            out.append(f"{label} есть и в обучении, и в тесте: {len(both)}")
    return out
