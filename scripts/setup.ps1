# Чистая установка EEG Studio на Windows. Бесплатно, без облака. Параметры: -Ml (нейросети), -Models (веса CLIP/DINOv2/Whisper), -Shortcut (ярлык на рабочем столе)
param([switch]$Ml, [switch]$Models, [switch]$Shortcut)
$ErrorActionPreference = "Stop"
function Test-Step([string]$What) { if ($LASTEXITCODE -ne 0) { throw "Не удалось: $What" } }  # 5.1 сама не замечает ошибки программ
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not (Test-Path ".venv\Scripts\python.exe")) { python -m venv .venv; Test-Step "создать окружение (нужен Python 3.12)" }
& .venv\Scripts\python -m pip install --upgrade pip
& .venv\Scripts\python -m pip install -r requirements-lock.txt  # ровно те версии, на которых пройдена проверка
Test-Step "установить библиотеки (проверьте интернет)"
if ($Ml) {
  if (-not (Test-Path ".venv-ml\Scripts\python.exe")) { python -m venv .venv-ml }
  $gpu = (& nvidia-smi --query-gpu=name --format=csv,noheader 2>$null)
  Write-Host "GPU: $gpu"
  if ($gpu) { & .venv-ml\Scripts\python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128 }
  else { & .venv-ml\Scripts\python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu }
  & .venv-ml\Scripts\python -m pip install -r requirements-ml.txt
  & .venv-ml\Scripts\python -c "import torch;print('torch',torch.__version__,'cuda',torch.cuda.is_available())"
}
if ($Models) { & .venv-ml\Scripts\python scripts\fetch_models.py }
if ($Shortcut) {
  & (Join-Path $PSScriptRoot "create_shortcut.ps1") -Root $root
}
Write-Host "Готово. Запуск: EEG-Studio.bat или ярлык."
