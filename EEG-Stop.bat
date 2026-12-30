@echo off
rem Корректно закрыть студию. Во время записи студия откажется закрываться и скажет об этом.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" exit /b 1
start "" ".venv\Scripts\pythonw.exe" launch.py --stop
