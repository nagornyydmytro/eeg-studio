@echo off
rem Запуск EEG Studio одним действием (сервер только на 127.0.0.1) и открытие окна студии.
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" ( echo Run scripts\setup.ps1 first & pause & exit /b 1 )
start "" ".venv\Scripts\pythonw.exe" launch.py
