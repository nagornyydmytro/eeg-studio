"""Рабочий процесс локальных моделей (окружение .venv-ml): эмбеддинги изображений CLIP / DINOv2 и транскрипция Whisper.
Только локальные веса (local_files_only=True); сети нет. Вызов: python -m eeg_studio.ml.models_worker <job.json>
job: {"mode": "embed", "model": "clip|dinov2", "dir": "...", "images": ["a.png",...], "out": "emb.npy"} или
     {"mode": "whisper", "dir": "...", "audio": "x.webm|wav", "out": "t.json", "language": "ru"}"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def embed(job: dict) -> dict:
    import torch
    from PIL import Image
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ims = [Image.open(p).convert("RGB") for p in job["images"]]
    if job["model"] == "clip":
        from transformers import CLIPModel, CLIPProcessor
        m = CLIPModel.from_pretrained(job["dir"], local_files_only=True).to(dev).eval()
        pr = CLIPProcessor.from_pretrained(job["dir"], local_files_only=True)
        with torch.no_grad():
            z = m.get_image_features(**{k: v.to(dev) for k, v in pr(images=ims, return_tensors="pt").items()})
            z = z if isinstance(z, torch.Tensor) else z.pooler_output
    else:
        from transformers import AutoImageProcessor, AutoModel
        m = AutoModel.from_pretrained(job["dir"], local_files_only=True).to(dev).eval()
        pr = AutoImageProcessor.from_pretrained(job["dir"], local_files_only=True)
        with torch.no_grad():
            z = m(**{k: v.to(dev) for k, v in pr(images=ims, return_tensors="pt").items()}).pooler_output
    z = torch.nn.functional.normalize(z.float(), dim=1).cpu().numpy()
    np.save(job["out"], z)
    return {"shape": list(z.shape), "device": dev}


def whisper(job: dict) -> dict:
    import torch
    from transformers import pipeline
    dev = 0 if torch.cuda.is_available() else -1
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"  # только локальные файлы
    asr = pipeline("automatic-speech-recognition", model=job["dir"], device=dev)
    gen = {"language": job.get("language", "ru"), "task": "transcribe"}
    r = asr(job["audio"], return_timestamps="word", generate_kwargs=gen)
    words = [{"word": c["text"].strip(), "start": c["timestamp"][0], "end": c["timestamp"][1], "prob": None} for c in r.get("chunks", []) if c["timestamp"][0] is not None]
    out = {"language": gen["language"], "segments": [{"start": words[0]["start"] if words else 0.0, "end": words[-1]["end"] if words and words[-1]["end"] else 0.0,
                                                      "text": r["text"].strip(), "avg_logprob": None, "words": words}]}
    Path(job["out"]).write_text(json.dumps(out, ensure_ascii=False), "utf-8")
    return {"n_words": len(words)}


if __name__ == "__main__":
    j = json.loads(Path(sys.argv[1]).read_text("utf-8"))
    print(json.dumps({"embed": embed, "whisper": whisper}[j["mode"]](j)))
