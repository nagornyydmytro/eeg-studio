<p align="center"><img src="assets/logo.svg" width="88" alt="EEG Studio logo: a wave with six electrode dots"></p>
<h1 align="center">EEG Studio</h1>
<p align="center">A local EEG and brain-computer interface lab for a six-channel board.<br>Guided experiments, checked recordings, reports, and models that must pass an independent test.</p>
<p align="center"><b>English</b> · <a href="README.ru.md">Русский</a></p>

<p align="center"><a href="https://github.com/nagornyydmytro/eeg-studio/releases"><b>Download for Windows 11</b></a> · <a href="https://github.com/nagornyydmytro/eeg-studio/releases/download/v0.1.0/eeg-studio-demo.mp4">Watch the demo</a> · No board needed: a demo mode is included</p>

![EEG Studio on simulated data: live signal, recording explorer, report and experiment catalogue](docs/img/demo.gif)

EEG Studio runs on your own computer. It needs no account and no cloud, and it works without a board: a simulator is included.

> **A research and learning tool, not a medical device.** It does not diagnose, and it does not read thoughts.
>
> **Mental control is not confirmed.** The studio has no confirmed result on a person: not for controlling anything by imagined movement, not for recognising images. Synthetic data only shows that the program works. Details are in [limitations](docs/LIMITATIONS.en.md).

## What you can do

| Section | Purpose |
|---|---|
| Signal | live traces, spectrum, spectrogram, contact quality, recording |
| Experiments | [guided protocols](docs/EXPERIMENTS.md) with voice prompts: rhythms, muscles, heart, eyes, imagined movement, images, hearing, attention, memory, evoked responses |
| Results | reports as PNG, PDF and CSV, history, comparison between recordings, a diary |
| Neurofeedback | a lamp that responds to the power of your own rhythm; the demonstration is kept apart from the blind test |
| Models | personal models, tested on recordings they have never seen, with muscle and eye checks |
| Control | a virtual playground; real control of Windows is off by default |

| Report | Live signal |
|---|---|
| ![Alpha rhythm report: conclusion, measures, spectrum](docs/img/report.png) | ![Six live traces, spectrum, spectrogram and band power](docs/img/signal.png) |

All pictures show simulated data.

New in this version:

- 29 new experiments on attention, memory, errors, hearing, movement and spectra, each with checked references
- a demo mode that shows a full recording and report without a board
- an interface in English and Russian
- adapters for Lab Streaming Layer, BrainFlow and Chords boards on USB, tested without real devices
- import of BDF, BrainVision, EEGLAB and XDF files; export to EDF, BrainVision and BIDS
- a 3D head view that shows electrode positions

## Demo video

[Watch the demo (simulated data)](https://github.com/nagornyydmytro/eeg-studio/releases/download/v0.1.0/eeg-studio-demo.mp4).

## Supported hardware

| Source | Status |
|---|---|
| Simulator | works; used in the automated tests |
| NPG Lite Beast by Upside Down Labs, 6 channels, 500 Hz, Bluetooth LE | connects and records on one real board. The full hardware acceptance is **not finished**, and input 6 did not respond to touch on that board |
| Other boards through LSL, BrainFlow or Chords firmware on USB | adapters tested with synthetic data only, no real device. They need extra libraries and an installation from source: [details](docs/HARDWARE_ADAPTERS.md) |
| Files: CSV, NPZ, EDF, BDF, BrainVision, EEGLAB, XDF, BIDS, local MOABB exports | import works |

NPG Lite values are ADC counts, not microvolts. What the board can and cannot do: [docs/HARDWARE_CAPABILITIES.md](docs/HARDWARE_CAPABILITIES.md) (in Russian).

## Quick start

You need Windows 11 and Chrome or Edge.

**Installer.** Run `EEG-Studio-<version>-Setup.exe`. It needs no administrator rights, no Python and no internet connection. The file has no publisher signature, so Windows may show a SmartScreen warning: see [installation](docs/INSTALL.md). Download it from [the releases page](https://github.com/nagornyydmytro/eeg-studio/releases). Everyday use needs no terminal: [first start and use](docs/INSTALL.md#first-start-and-everyday-use-without-a-terminal).

**From the source code**, with Python 3.12:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1 -Shortcut
```

Then open **EEG Studio** from the desktop.

**Optional add-ons, not included.** Neural networks (EEGNet, Conformer), CLIP and DINOv2 image analysis and Whisper speech recognition are not part of the installer or the repository, and the main program works without them. In an installation from source, `scripts\setup.ps1 -Ml -Models` downloads them (several gigabytes, under their own terms): see [installation](docs/INSTALL.md).

### Try it without a board

Choose the demo on the **Home** screen. The program makes a synthetic participant and opens a tour: a report, the recording explorer, playback, a complete experiment on the simulator. Your own participants are hidden meanwhile, and one click deletes the demo.

With an installation from source, a script can also create six synthetic recordings with reports:

```powershell
.venv\Scripts\python examples\make_demo.py
```

One of them, `lamp-none`, contains no effect on purpose. Its report should say that recognition is not confirmed. See [examples](examples/README.md) (in Russian).

### Your first experiment

1. Unplug USB and the charger. Electrodes may touch the body only while the board runs on its battery.
2. Follow [the first connection guide](docs/FIRST_CONNECTION.en.md).
3. Open **Experiments** and choose the alpha rhythm protocol: three cycles of 30 seconds with eyes open and 30 seconds with eyes closed.
4. Read the report. In many people the alpha rhythm grows when the eyes close, so it is a good first check of the electrodes. One recording proves nothing.

## Technology

| Part | Built with |
|---|---|
| Server | Python 3.12, FastAPI, Uvicorn |
| Signal processing | NumPy, SciPy |
| Models | scikit-learn, pyRiemann; optional PyTorch environment |
| Interface | plain JavaScript and canvas, no build step |
| Board link | Bluetooth LE through Bleak |
| Installer | Inno Setup |

## How it works

```mermaid
flowchart LR
  SRC[Board, simulator or file] --> HUB[Signal hub]
  HUB --> UI[Browser interface]
  HUB --> REC[Recording with checksums]
  PROT[Protocol catalogue] --> ENG[Experiment engine]
  ENG <--> HUB
  REC --> AN[Versioned analysis]
  AN --> REP[Report: PNG, PDF, CSV]
  AN --> MOD[Personal model]
  MOD --> TEST{Independent test<br/>on new recordings}
  TEST -->|passed| PLAY[Virtual playground]
  TEST -->|failed| KEEP[Result is kept and shown]
```

The server is written in Python (FastAPI) and listens on `127.0.0.1` only. The interface is plain JavaScript with no build step. More: [architecture](docs/ARCHITECTURE.md), [local API](docs/API.md) (both in Russian).

## Scientific basis

Each protocol in the catalogue carries its own references and states what it cannot show. Starting points:

- Schalk, Gerwin; McFarland, Dennis J; Hinterberger, Thilo et al. (2009). [EEG Motor Movement/Imagery Dataset](https://doi.org/10.13026/C28G6P). physionet.org.
- Schalk G, McFarland DJ, Hinterberger T et al. (2004). [BCI2000: a general-purpose brain-computer interface (BCI) system](https://doi.org/10.1109/TBME.2004.827072). IEEE Trans Biomed Eng.
- Pfurtscheller G, Lopes da Silva FH (1999). [Event-related EEG/MEG synchronization and desynchronization: basic principles](https://doi.org/10.1016/S1388-2457(99)00141-8). Clinical Neurophysiology.
- Klimesch W (1999). [EEG alpha and theta oscillations reflect cognitive and memory performance: a review and analysis](https://doi.org/10.1016/S0165-0173(98)00056-3). Brain Research Reviews.
- Klimesch W, Sauseng P, Hanslmayr S (2007). [EEG alpha oscillations: the inhibition-timing hypothesis](https://doi.org/10.1016/j.brainresrev.2006.06.003). Brain Res Rev.
- Jayaram V, Barachant A (2018). [MOABB: trustworthy algorithm benchmarking for BCIs](https://doi.org/10.1088/1741-2552/aadea0). J Neural Eng.

More: [methods and what was checked](docs/BCI_METHODS_EVIDENCE.md) (in Russian), [evidence behind the experiments](docs/research/EVIDENCE.en.md). The references describe published work; they do not show that this program reproduces it on a person.

## How results are judged

- A model is tested only on new recordings. Each further attempt faces a stricter threshold, and interrupted attempts count.
- If tasks differ by muscle or eye activity, the result does not pass.
- Negative results are kept and shown in the same way as positive ones.
- Simulated signals, open datasets and recordings of people are never mixed.

## Privacy and safety

- Recordings stay on your computer. The program sends nothing by itself; two things use the internet, both only when you press the button: generating new voice phrases sends the instruction text, and the firmware wizard downloads two files from GitHub. Neither sends any signal. Sharing the live signal on the local network through LSL is off until you turn it on.
- Recordings are not encrypted, and there are no passwords.
- Flickering stimuli are locked because they can trigger seizures in some people.
- The two experiments that play spoken words are locked: the studio cannot confirm that a word was heard.
- Emergency stop for control: **Ctrl+Alt+Shift+X**.

More: [security](SECURITY.md).

## Documentation

| For | Read |
|---|---|
| Everyone | [Installation](docs/INSTALL.md) · [Experiments](docs/EXPERIMENTS.md) · [Limitations](docs/LIMITATIONS.en.md) · [First connection](docs/FIRST_CONNECTION.en.md) |
| Researchers | [Methods and literature](docs/BCI_METHODS_EVIDENCE.md) · [Neurofeedback](docs/NEUROFEEDBACK.md) · [Other EEG software](docs/ECOSYSTEM_REVIEW.md) |
| Developers | [Contributing](CONTRIBUTING.md) · [Create an experiment](docs/dev/CREATE_EXPERIMENT.md) · [Add a device](docs/dev/ADD_DEVICE.md) · [Architecture](docs/ARCHITECTURE.md) |
| Project | [Roadmap](ROADMAP.md) · [Changelog](CHANGELOG.md) · [Code of conduct](CODE_OF_CONDUCT.md) · [Citation](CITATION.cff) |

Many of the longer documents are still in Russian.

## Acknowledgements

- [Upside Down Labs](https://upsidedownlabs.tech/) for the NPG Lite board and open firmware. EEG Studio is not affiliated with them.
- NumPy, SciPy, scikit-learn, pyRiemann, Matplotlib, FastAPI and Bleak. The full list with licences is in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- [PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/) and [MOABB](https://github.com/NeuroTechX/moabb) for open data and benchmarks.

## Licence

EEG Studio is free software under the [GNU General Public License, version 3](LICENSE) only. It comes without any warranty. Third-party parts keep their own licences: [notices](THIRD_PARTY_NOTICES.md).

## Support the project

If EEG Studio is useful or interesting to you, a GitHub star helps other people find it. Bug reports, criticism of the test procedure and reports from other boards help even more.
