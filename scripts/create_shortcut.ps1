param([Parameter(Mandatory = $true)][string]$Root)
# Creates the EEG Studio desktop shortcut: .venv pythonw runs launch.py without a console window.
$desktop = [Environment]::GetFolderPath("Desktop")
$lnk = Join-Path $desktop "EEG Studio.lnk"
$ws = New-Object -ComObject WScript.Shell
$s = $ws.CreateShortcut($lnk)
$s.TargetPath = Join-Path $Root ".venv\Scripts\pythonw.exe"
$s.Arguments = '"' + (Join-Path $Root "launch.py") + '"'
$s.WorkingDirectory = $Root
$s.IconLocation = (Join-Path $Root "assets\eeg-studio.ico")
$s.Description = "EEG Studio"
$s.Save()
Write-Output $lnk
