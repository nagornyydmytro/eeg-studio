# Installation

**English** · [Русский](INSTALL.ru.md)

EEG Studio is tested on Windows 11 only. Linux and macOS are not supported: [what is missing](dev/PLATFORMS.md).

## Installer

One file. It needs no terminal, no administrator rights and no internet connection, because Python 3.12 and all libraries are inside. Download it from [the releases page](https://github.com/nagornyydmytro/eeg-studio/releases).

1. Run `EEG-Studio-<version>-Setup.exe`.
2. Compare its checksum with the one on the release page: `Get-FileHash .\EEG-Studio-<version>-Setup.exe`. If they differ, do not run the file.

   The installer has no publisher signature, so Windows may show a SmartScreen warning. A matching checksum only shows that your file is the one listed on the release page. It is not a signature and not a safety check. Do not bypass the warning on the strength of the checksum alone. Continue (**More info**, **Run anyway**) only if you took the file from the project's own release page and you choose to trust its author. Otherwise, or if your organisation forbids unsigned software, do not run it; install from source.

3. Open **EEG Studio** from the Start menu.

### First start and everyday use, without a terminal

The studio opens in its own window on your computer. The **RU/EN** button at the bottom of the left bar changes the language.

**Look around without a board.** On **Home**, press **Demonstration**. The studio prepares a synthetic participant with recordings and reports; your own participants are hidden meanwhile. The yellow bar at the top has **Exit** and **Delete demo**.

**Record yourself.** Hardware acceptance is not finished (0 of 8 stages), and most experiments have never been run with a person. A recording made with the board is not a verified measurement.

1. Unplug USB and the charger. While anything is on your body, the board runs on its battery only.
2. On **Home**, create a participant. The participant reads and accepts the consent points.
3. Connect the board under **Hardware**, following the [first connection guide](FIRST_CONNECTION.en.md).
4. Open **Experiments**, choose **Alpha rhythm**, place the electrodes as the card shows and follow the prompts.
5. Read the report under **Results**. There you can also save it and look at the recording.

**Finish.** Stop the experiment or recording first, then choose **Stop EEG Studio** in the Start menu.

| Task | How |
|---|---|
| Update | Run the installer of the new version. It closes EEG Studio, backs up your data and keeps the previous version on disk |
| Go back | Start menu, **EEG Studio - previous version**, or Settings, Maintenance |
| Stop | Start menu, **Stop EEG Studio**. Closing the window does not stop a recording |
| Remove | Windows Settings, Apps. Your recordings stay |

The program is in `%LOCALAPPDATA%\Programs\EEG Studio`. Recordings are kept apart, in `%LOCALAPPDATA%\EEG-Studio\data`. An installation from source keeps recordings in its own `data` folder, which the installer does not see. The two cannot run at the same time because they use the same port.

Updating, going back and removing all refuse to start during a recording.

If recordings were already converted by a newer version, an older version cannot open them, and the switch is refused.

The adapters for LSL, BrainFlow and Chords boards on USB need extra libraries, which the installer does not contain. Use an installation from source for them.

The installer was tested on one Windows 11 computer that already had Python and the Visual C++ runtime. A completely clean Windows has not been tested.

## From source

You need Windows 11, Python 3.12 available as `python`, Chrome or Edge, and an internet connection during setup. A real board also needs Bluetooth LE.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Shortcut
```

The script creates `.venv`, installs the exact versions from `requirements-lock.txt` and adds a desktop shortcut. Without `-Shortcut`, start the program with `EEG-Studio.bat`.

**Optional neural networks.** The main program does not need them. `-Ml` creates `.venv-ml` with PyTorch (several gigabytes). `-Models` downloads CLIP, DINOv2 and Whisper weights from Hugging Face. Check [their terms](../THIRD_PARTY_NOTICES.md) first.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Ml -Models
```

**Other boards through LSL, BrainFlow or USB:** `.venv\Scripts\python -m pip install -r requirements-hardware.txt`. See [hardware adapters](HARDWARE_ADAPTERS.md).

**Check the setup:**

```powershell
.venv\Scripts\python -m pytest tests\test_core.py
.venv\Scripts\python examples\make_demo.py --no-png
```

**Go back and stop:** `EEG-Rollback.bat` and `EEG-Stop.bat`. **Remove:** stop the program, save backups of the participants, then delete the folder and the shortcut. The `data` folder inside holds all recordings.

## Settings

| Variable | Purpose |
|---|---|
| `EEG_STUDIO_PORT` | port, 8765 by default |
| `EEG_STUDIO_DATA` | data folder |
| `EEG_STUDIO_WEIGHTS` | folder with optional model weights |

## Problems

| What you see | What to do |
|---|---|
| "Another EEG Studio is running" | close the copy installed from source, or the program that uses port 8765 |
| The window does not open | read `server.log` and `server-crash.log` in the data folder |
| The installer says EEG Studio is busy | finish the recording or calculation, then run the installer again |
| The new version did not pass its check | the previous version still works; keep the installer log and report the problem |

## Build the installer

You need [Inno Setup 7](https://jrsoftware.org/isinfo.php). A portable copy works: run its installer with `/PORTABLE=1`.

```powershell
.venv\Scripts\python scripts\build_release.py --out D:\release --iscc <path>\ISCC.exe
```

The script takes files known to git, checks the Python download against a fixed checksum, and writes the installer, `SHA256SUMS.txt` and `manifest.json`. `scripts/e2e_installer.py <folder>` builds two versions and tries installing, updating, going back and removing in a separate folder. For a silent test by hand that leaves the registry and your shortcuts alone:

```powershell
EEG-Studio-<version>-Setup.exe /VERYSILENT /SUPPRESSMSGBOXES /ISOLATED=1 /DIR=D:\test\app
```

Python 3.12.10 is the last 3.12 release with Windows files from python.org. Later security fixes for 3.12 exist only as source code, so a move to a newer Python is on the [roadmap](../ROADMAP.md).
