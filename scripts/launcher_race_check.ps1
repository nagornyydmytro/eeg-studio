# Проверка единственного экземпляра: 4 лаунчера одновременно на ОТДЕЛЬНОМ порту и данных; рабочая студия не затрагивается.
$root = Split-Path $PSScriptRoot -Parent
$py = Join-Path $root ".venv\Scripts\pythonw.exe"
$env:EEG_STUDIO_PORT = "8798"; $env:EEG_STUDIO_NO_WINDOW = "1"; $env:EEG_STUDIO_DATA = Join-Path $env:TEMP "eeg-race-$PID"
$t = Get-Date
$p = 1..4 | % { Start-Process $py -ArgumentList "`"$root\launch.py`"" -WindowStyle Hidden -PassThru }
$p | % { $_.WaitForExit(150000) | Out-Null }
$lst = @(Get-NetTCPConnection -LocalPort 8798 -State Listen -EA 0 | Select-Object -Expand OwningProcess -Unique)
"seconds=$([int]((Get-Date)-$t).TotalSeconds) listeners=$($lst.Count)"
Start-Process $py -ArgumentList "`"$root\launch.py`" --stop" -Wait
Start-Sleep 5
Remove-Item -Recurse -Force $env:EEG_STUDIO_DATA -EA 0
