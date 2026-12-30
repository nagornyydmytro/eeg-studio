@echo off
rem Вернуть предыдущую рабочую версию студии. Спросит подтверждение; данные сохраняются.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" exit /b 1
start "" ".venv\Scripts\pythonw.exe" scripts\version_tool.py --previous
