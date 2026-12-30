# Windows-only parts

EEG Studio is developed and tested on Windows 11. **Linux and macOS are not supported.** The server and analysis are ordinary Python, but nobody has run them there. This list shows what a port would need.

| Part | Where | Windows-only because | Needed elsewhere |
|---|---|---|---|
| Launcher and watchdog | `launch.py` | `pythonw.exe`, named mutexes, `netstat`, browser paths from the registry, `user32` window control | a lock file, process handling by PID, browser lookup, a desktop entry |
| Data folder lock | `eeg_studio/maintenance.py` | the lock uses `msvcrt` and is **skipped** on other systems, so two copies could write to one folder | `fcntl.flock`; without it, a port is unsafe for recordings |
| Priority during recording | `eeg_studio/labguard.py` | `SetPriorityClass`, `taskkill` | `os.nice`, process groups |
| Emergency key and Windows actions | `eeg_studio/control/` | global hotkey and input through the Windows API | keep real control off; only the virtual playground |
| Bluetooth | `eeg_studio/sources/npg_lite.py` | Bleak itself supports other systems, but only the WinRT backend was tried | tests with a real board; `requirements-lock.txt` pins `winrt-*` packages |
| Voice | `web/js/cues.js`, `scripts/voice_generate.py` | relies on Windows voices; the key is stored with DPAPI | other voices, another key store |
| Fonts | interface and `eeg_studio/report_image.py` | Segoe UI first, then a fallback | check layout with the fallback font |
| Changing versions | `scripts/version_tool.py`, `scripts/packaged.py` | mutexes, `taskkill`, message boxes | a package manager can replace both |
| Setup | `scripts/setup.ps1`, `*.bat`, `packaging/windows/` | PowerShell and Inno Setup | a shell script and a separate lock file |

A sensible first step is to run the unit tests on Linux in CI and record which ones fail. Support may be claimed only after a real recording passes there.
