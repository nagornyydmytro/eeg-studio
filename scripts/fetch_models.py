"""Явная (по запросу владельца) загрузка бесплатных локальных весов в data/encoders и data/whisper. Запускать окружением .venv-ml:
  .venv-ml\\Scripts\\python scripts\\fetch_models.py [clip] [dinov2] [whisper]
Приложение само ничего не скачивает. Весы остаются локально; лицензии: CLIP (MIT, OpenAI), DINOv2-small (Apache-2.0, Meta), Whisper-tiny (MIT/Apache-2.0)."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("EEG_STUDIO_WEIGHTS", ROOT / "data"))
REPOS = {"clip": ("openai/clip-vit-base-patch32", DATA / "encoders" / "clip"), "dinov2": ("facebook/dinov2-small", DATA / "encoders" / "dinov2"),
         "whisper": ("openai/whisper-tiny", DATA / "whisper" / "tiny")}
if __name__ == "__main__":
    from huggingface_hub import snapshot_download
    for k in (sys.argv[1:] or list(REPOS)):
        repo, dest = REPOS[k]
        dest.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo, local_dir=str(dest), allow_patterns=["*.json", "*.txt", "*.safetensors", "pytorch_model.bin", "merges.txt", "vocab*", "*.model"])
        print("OK", k, dest)
