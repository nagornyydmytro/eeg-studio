"""Рабочий процесс нейросетей (P7). Запускается ОТДЕЛЬНЫМ интерпретатором из окружения .venv-ml (torch): python -m eeg_studio.ml.nets_worker <job_dir>.
Не импортирует остальной код проекта (только numpy/torch/sklearn). Вход: X_train.npy (n,ch,T), y_train.npy, X_test.npy, y_test.npy, cfg.json.
Выход: progress.json (на каждой эпохе), checkpoint.pt (после каждой эпохи; возобновление), result.json. Отмена: файл cancel. CPU-запасной вариант,
если CUDA недоступна или не хватает памяти. Результат на тесте считается ОДИН раз в конце; тест не участвует в раннем останове (для него отдельная валидация из train)."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np


def build_model(arch: str, n_ch: int, n_t: int, n_cls: int, fs: float):
    import torch
    from torch import nn

    class EEGNet(nn.Module):
        """Lawhern et al. 2018 (EEGNet-8,2): временная свёртка, depthwise пространственная, separable."""

        def __init__(self, F1=8, D=2, F2=16, drop=0.5):
            super().__init__()
            k1 = max(8, int(fs // 2))
            k1 -= k1 % 2
            self.b1 = nn.Sequential(nn.Conv2d(1, F1, (1, k1 + 1), padding=(0, k1 // 2), bias=False), nn.BatchNorm2d(F1),
                                    nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False), nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(drop))
            self.b2 = nn.Sequential(nn.Conv2d(F1 * D, F1 * D, (1, 16), padding=(0, 8), groups=F1 * D, bias=False), nn.Conv2d(F1 * D, F2, 1, bias=False), nn.BatchNorm2d(F2),
                                    nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(drop))
            with torch.no_grad():
                n = self.b2(self.b1(torch.zeros(1, 1, n_ch, n_t))).numel()
            self.fc = nn.Linear(n, n_cls)

        def forward(self, x):
            return self.fc(self.b2(self.b1(x.unsqueeze(1))).flatten(1))

    class Conformer(nn.Module):
        """Компактный Conformer (Song et al. 2023, уменьшенный): свёрточный патч-эмбеддинг + 2 слоя transformer-encoder + классификатор."""

        def __init__(self, d=32, heads=4, layers=2, drop=0.4):
            super().__init__()
            k = max(8, int(fs // 4))
            self.emb = nn.Sequential(nn.Conv2d(1, d, (1, k), padding=(0, k // 2)), nn.Conv2d(d, d, (n_ch, 1)), nn.BatchNorm2d(d), nn.ELU(), nn.AvgPool2d((1, 15), (1, 5)), nn.Dropout(drop))
            with torch.no_grad():
                t = self.emb(torch.zeros(1, 1, n_ch, n_t)).shape[-1]
            self.pos = nn.Parameter(torch.zeros(1, t, d))
            self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, d * 2, drop, batch_first=True, norm_first=True), layers)
            self.fc = nn.Sequential(nn.LayerNorm(d), nn.Dropout(drop), nn.Linear(d, n_cls))

        def forward(self, x):
            z = self.emb(x.unsqueeze(1)).squeeze(2).transpose(1, 2) + self.pos
            return self.fc(self.enc(z).mean(1))

    return {"eegnet": EEGNet, "conformer": Conformer}[arch]()


def _bacc(y, p, n):
    r = [np.mean(p[y == c] == c) for c in range(n) if (y == c).any()]
    return float(np.mean(r))


def _encoder(n_ch: int, d: int = 32):
    from torch import nn
    return nn.Sequential(nn.Conv1d(n_ch, 32, 25, padding=12), nn.BatchNorm1d(32), nn.ELU(), nn.AvgPool1d(4), nn.Conv1d(32, d, 9, padding=4), nn.BatchNorm1d(d), nn.ELU(),
                         nn.AdaptiveAvgPool1d(1), nn.Flatten())


def ssl_main(job: Path, cfg: dict) -> int:
    """Самообучение персонального энкодера (маскированное восстановление) и извлечение эмбеддингов. Без меток."""
    import torch
    from torch import nn
    X = np.load(job / "X_all.npy")
    mu, sd = X.mean((0, 2), keepdims=True), X.std((0, 2), keepdims=True) + 1e-9
    n_ch = X.shape[1]
    dev = "cuda" if (cfg.get("device", "auto") in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])  # место маски тоже по зерну: иначе расчёт из паспорта не повторить
    enc = _encoder(n_ch).to(dev)
    dec = nn.Sequential(nn.Linear(32, 256), nn.ELU(), nn.Linear(256, n_ch * 64)).to(dev)
    init = job / "encoder_init.pt"
    if init.exists():  # продолжение обучения (непрерывное обучение)
        c = torch.load(init, map_location=dev, weights_only=False)
        enc.load_state_dict(c["enc"]); dec.load_state_dict(c["dec"]); mu, sd = c["mu"], c["sd"]
    Xt = torch.tensor((X - mu) / sd, dtype=torch.float32)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()), lr=cfg["lr"])
    hist = []
    T = X.shape[2]
    for ep in range(cfg["epochs"]):
        perm = torch.randperm(len(Xt)); tot = 0.0
        for i in range(0, len(perm), cfg["batch"]):
            xb = Xt[perm[i:i + cfg["batch"]]].to(dev)
            a = int(rng.integers(0, T - 64)); tgt = xb[:, :, a:a + 64].clone()
            xm = xb.clone(); xm[:, :, a:a + 64] = 0  # скрываем фрагмент, восстанавливаем по остальному
            loss = ((dec(enc(xm)).view(-1, n_ch, 64) - tgt) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tot += float(loss) * len(xb)
        hist.append(tot / len(Xt))
    torch.save({"enc": enc.state_dict(), "dec": dec.state_dict(), "mu": mu, "sd": sd, "n_ch": n_ch}, job / "encoder.pt")
    enc.eval()
    emb = {}
    with torch.no_grad():
        for name in cfg.get("embed", []):
            Z = torch.tensor((np.load(job / f"{name}.npy") - mu) / sd, dtype=torch.float32)
            emb[name] = torch.cat([enc(Z[i:i + 256].to(dev)).cpu() for i in range(0, len(Z), 256)]).numpy()
            np.save(job / f"E_{name}.npy", emb[name])
    (job / "result.json").write_text(json.dumps({"status": "done", "device": dev, "loss": hist, "continued": init.exists()}), "utf-8")
    return 0


def export_main(job: Path, cfg: dict) -> int:
    """Экспорт обученного персонального энкодера в переносимый формат: encoder.safetensors (только тензоры, без pickle) + manifest.json."""
    import hashlib
    import torch
    from safetensors.torch import save_file
    c = torch.load(job / "encoder.pt", map_location="cpu", weights_only=False)  # свой файл, созданный самообучением в этом проекте
    out = Path(cfg["out_dir"]); out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in c["enc"].items()}, str(out / "encoder.safetensors"))
    man = {"architecture": "project_encoder_v1", "n_channels": int(c["n_ch"]), "embedding_dim": 32, "weights": "encoder.safetensors",
           "sha256": hashlib.sha256((out / "encoder.safetensors").read_bytes()).hexdigest(),
           "norm_mean": np.asarray(c["mu"]).reshape(-1).tolist(), "norm_std": np.asarray(c["sd"]).reshape(-1).tolist()}
    (out / "manifest.json").write_text(json.dumps(man), "utf-8")
    (job / "result.json").write_text(json.dumps({"status": "done"}), "utf-8")
    return 0


def embed_main(job: Path, cfg: dict) -> int:
    """Инференс внешних весов: строгая загрузка safetensors в архитектуру project_encoder_v1, эмбеддинги окон X.npy -> E.npy (вход уже нормирован)."""
    import torch
    from safetensors.torch import load_file
    try:
        n_ch = int(cfg["n_channels"])
        enc = _encoder(n_ch)
        enc.load_state_dict(load_file(cfg["weights_path"]), strict=True)
        enc.eval()
        X = torch.tensor(np.load(job / "X.npy"), dtype=torch.float32)
        with torch.no_grad():
            E = torch.cat([enc(X[i:i + 256]) for i in range(0, len(X), 256)]).numpy()
        np.save(job / "E.npy", E)
        res = {"status": "done", "dim": int(E.shape[1])}
    except Exception as e:  # несовместимые веса: понятная причина вместо молчаливого результата
        res = {"status": "error", "error": f"{type(e).__name__}: {str(e)[:300]}"}
    (job / "result.json").write_text(json.dumps(res), "utf-8")
    return 0 if res["status"] == "done" else 3


def main(job: Path) -> int:
    import torch
    from torch import nn

    cfg = json.loads((job / "cfg.json").read_text("utf-8"))
    if cfg.get("mode") == "ssl":
        return ssl_main(job, cfg)
    if cfg.get("mode") == "export":
        return export_main(job, cfg)
    if cfg.get("mode") == "embed":
        return embed_main(job, cfg)
    Xtr, ytr = np.load(job / "X_train.npy"), np.load(job / "y_train.npy")
    Xte, yte = np.load(job / "X_test.npy"), np.load(job / "y_test.npy")
    g = np.load(job / "g_train.npy") if (job / "g_train.npy").exists() else np.arange(len(ytr))
    n_cls, fs, arch = int(cfg["n_classes"]), float(cfg["fs"]), cfg["arch"]
    torch.manual_seed(cfg["seed"]); np.random.seed(cfg["seed"])
    want = cfg.get("device", "auto")
    dev = "cuda" if (want in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
    # валидация для раннего останова — целые группы (испытания) из ОБУЧАЮЩИХ данных; тест не трогаем
    rng = np.random.default_rng(cfg["seed"])
    ug = np.unique(g); rng.shuffle(ug)
    vg = set(ug[: max(1, len(ug) // 5)].tolist())
    vm = np.array([x in vg for x in g])
    mu, sd = Xtr[~vm].mean((0, 2), keepdims=True), Xtr[~vm].std((0, 2), keepdims=True) + 1e-9  # нормировка только по обучающей части
    nz = lambda a: torch.tensor((a - mu) / sd, dtype=torch.float32)
    tr_x, tr_y, va_x, va_y = nz(Xtr[~vm]), torch.tensor(ytr[~vm]), nz(Xtr[vm]), ytr[vm]
    te_x = nz(Xte)
    ck = job / "checkpoint.pt"
    state = {"epoch": 0, "best": -1.0, "best_state": None, "history": []}

    def run(device):
        model = build_model(arch, Xtr.shape[1], Xtr.shape[2], n_cls, fs).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=1e-2)
        if ck.exists():
            c = torch.load(ck, map_location=device, weights_only=False)
            if c.get("cfg_key") == cfg["key"]:
                model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); state.update(c["state"])
        resumed = state["epoch"] > 0
        lossf = nn.CrossEntropyLoss(weight=torch.tensor(cfg["class_weights"], dtype=torch.float32, device=device))
        t0 = time.time()
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        bad = 0
        for ep in range(state["epoch"], cfg["epochs"]):
            if (job / "cancel").exists():
                return model, "cancelled", resumed, t0
            model.train()
            perm = torch.randperm(len(tr_y))
            for i in range(0, len(perm), cfg["batch"]):
                ix = perm[i:i + cfg["batch"]]
                xb = tr_x[ix].to(device)
                xb = xb + 0.05 * torch.randn_like(xb)  # лёгкая аугментация шумом
                opt.zero_grad(); lossf(model(xb), tr_y[ix].to(device)).backward(); opt.step()
            model.eval()
            with torch.no_grad():
                pv = model(va_x.to(device)).argmax(1).cpu().numpy()
            acc = _bacc(va_y, pv, n_cls)
            state["history"].append({"epoch": ep + 1, "val_bacc": acc})
            if acc > state["best"]:
                state["best"], bad = acc, 0
                state["best_state"] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            state["epoch"] = ep + 1
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "state": state, "cfg_key": cfg["key"]}, ck)
            (job / "progress.json").write_text(json.dumps({"epoch": ep + 1, "epochs": cfg["epochs"], "val_bacc": acc, "device": device, "t": time.time() - t0}), "utf-8")
            if bad >= cfg["patience"]:
                break
        return model, "done", resumed, t0

    device, fallback = dev, None
    try:
        model, status, resumed, t0 = run(device)
    except RuntimeError as e:
        if dev == "cuda" and "out of memory" in str(e).lower():
            torch.cuda.empty_cache(); device, fallback = "cpu", "нехватка видеопамяти: переключено на CPU"
            model, status, resumed, t0 = run("cpu")
        else:
            raise
    vram = float(torch.cuda.max_memory_allocated() / 2 ** 20) if device == "cuda" else None
    out = {"status": status, "device": device, "fallback": fallback, "resumed": resumed, "epochs_done": state["epoch"], "history": state["history"], "vram_peak_mb": vram,
           "seconds": time.time() - t0, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if device == "cuda" else None,
           "n_params": int(sum(p.numel() for p in model.parameters()))}
    if status == "done":
        model.load_state_dict({k: v.to(device) for k, v in state["best_state"].items()})
        model.eval()
        with torch.no_grad():
            proba = torch.softmax(model(te_x.to(device)), 1).cpu().numpy()
        np.save(job / "proba_test.npy", proba)
        out.update({"test_bacc": _bacc(yte, proba.argmax(1), n_cls), "best_val_bacc": state["best"]})
    (job / "result.json").write_text(json.dumps(out), "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
