# Ввод ключа ElevenLabs: символы не видны, ключ шифруется Windows (DPAPI) под текущим пользователем и не попадает в проект, журналы и браузер.
$ErrorActionPreference = 'Stop'
$dir = Join-Path $env:LOCALAPPDATA 'EEGStudio'
$file = Join-Path $dir 'elevenlabs.dpapi'
$Host.UI.RawUI.WindowTitle = 'EEG Studio: ключ ElevenLabs'
Write-Host ''
Write-Host '  EEG Studio: озвучка ElevenLabs' -ForegroundColor White
Write-Host ''
Write-Host '  Вставьте ключ API (Ctrl+V или правая кнопка мыши) и нажмите Enter.'
Write-Host '  Символы скрыты: вместо них видны звёздочки.'
Write-Host ''
while ($true) {
    $s = Read-Host '  Ключ' -AsSecureString
    if ($s.Length -ge 20 -and $s.Length -le 200) { break }
    Write-Host '  Это не похоже на ключ: он длиннее. Скопируйте его целиком и вставьте ещё раз.' -ForegroundColor Yellow
}
New-Item -ItemType Directory -Force $dir | Out-Null
ConvertFrom-SecureString $s | Out-File -FilePath $file -Encoding ascii -Force
$s.Dispose()
Write-Host ''
Write-Host '  Готово. Ключ зашифрован и сохранён. Окно закроется само.' -ForegroundColor Green
Start-Sleep -Seconds 4
