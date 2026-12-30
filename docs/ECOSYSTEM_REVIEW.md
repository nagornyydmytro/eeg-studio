# Ecosystem review

What other EEG and BCI software does, what EEG Studio should reuse, and where it is weaker. Pages and repositories were read on 27 December 2026; nothing was installed or run. A detailed source-code reading of the NPG Lite projects (in Russian, 25 December 2026) is in [ECOSYSTEM_NPG_LITE.md](ECOSYSTEM_NPG_LITE.md).

**How to read the tables.** Numbers in brackets point to the sources below. "Not checked" means that the pages we read do not say; it does not mean the feature is missing. "Yes" means the project's own page states it. We make no claim that any EEG Studio feature is unique.

## Projects, licences, activity

| Project | What it is | Licence | Latest release or activity |
|---|---|---|---|
| [OpenBCI GUI](https://github.com/OpenBCI/OpenBCI_GUI) | desktop app for OpenBCI boards | MIT [1] | pushed 2026-04 [1] |
| [BrainFlow](https://github.com/brainflow-dev/brainflow) | acquisition library, many boards and languages | MIT [2] | 5.23.0, 2026-09 [2] |
| [MNE-Python](https://github.com/mne-tools/mne-python) | analysis library | BSD-3-Clause [3] | 1.13.2, 2026-09 [3] |
| [MNE-LSL](https://github.com/mne-tools/mne-lsl) | real-time streams for MNE | BSD-3-Clause [4] | 1.15.0, 2026-11 [4] |
| [Lab Streaming Layer](https://github.com/sccn/labstreaminglayer) | synchronised streaming between programs | liblsl: MIT; each subproject has its own [5] | pushed 2026-11 [5] |
| [OpenViBE](https://openvibe.inria.fr/features/) | visual BCI designer | AGPL-3.0 [6] | source 3.7.0 [6] |
| [BCI2000](https://www.bci2000.org/mediawiki/index.php/Main_Page) | BCI research platform | GPL, account needed for binaries [7] | page edited 2026-05 [7] |
| [EEGLAB](https://github.com/sccn/eeglab) | MATLAB analysis environment | core BSD-2-Clause, plugins differ [8] | pushed 2026-12 [8] |
| [Brainstorm](https://github.com/brainstorm-tools/brainstorm3) | MEG/EEG analysis application | GPL-3.0 [9] | 3.260601, 2026-06 [9] |
| [FieldTrip](https://github.com/fieldtrip/fieldtrip) | MATLAB analysis toolbox | GPL-3.0 [10] | pushed 2026-12 [10] |
| [NeuroPype](https://www.neuropype.io/) | visual pipelines, real time and offline | commercial; free academic licence on application [11] | not checked |
| [Timeflux](https://github.com/timeflux/timeflux) | Python framework for real-time biosignals | MIT [12] | 0.17.2, 2024-12 [12] |
| [PsychoPy](https://github.com/psychopy/psychopy) | stimulus presentation | GPL-3.0 [13] | 2026.2.5, 2026-10 [13] |
| [EEG-ExPy](https://github.com/NeuroTechX/EEG-ExPy) | classic EEG experiments for low-cost devices | BSD-3-Clause [14] | pushed 2026-12 [14] |
| [NeuroKit2](https://github.com/neuropsychology/NeuroKit) | physiological signal processing | MIT [15] | 0.3.0, 2026-11 [15] |
| [MOABB](https://github.com/NeuroTechX/moabb) | open BCI datasets and benchmarks | BSD-3-Clause [16] | 1.8.1, 2026-12 [16] |
| [Muse LSL](https://github.com/alexandrebarachant/muse-lsl) | Muse streaming and recording | BSD-3-Clause [17] | 2.5.3, 2026-09 [17] |
| [Mind Monitor](https://mind-monitor.com/FAQ.php) | mobile app for Muse | not checked [18] | not checked |
| [Chords-Web](https://github.com/upsidedownlabs/Chords-Web) | browser app for Upside Down Labs boards | **no licence file found** [19] | pushed 2026-12 [19] |
| [Chords-Python](https://github.com/upsidedownlabs/Chords-Python) | desktop tools and LSL for the same boards | MIT [20] | 0.2.2, 2026-10 [20] |
| [CortEX](https://github.com/upsidedownlabs/CortEX) | meditation neurofeedback on NPG Lite | GPL-3.0 [21] | pushed 2026-12 [21] |
| [Focion](https://github.com/upsidedownlabs/Focion), [Cuboid](https://github.com/upsidedownlabs/Cuboid) | beta-power neurofeedback games on NPG Lite | GPL-3.0 [22] | 2025-06, 2025-07 [22] |

## Feature matrix: live programs

| | EEG Studio | OpenBCI GUI | OpenViBE | BCI2000 | NeuroPype | Timeflux | Chords-Web | EEG-ExPy |
|---|---|---|---|---|---|---|---|---|
| Systems | Windows 11 only (tested) | Windows, macOS, Linux [1] | Windows installer, builds on Linux [6] | most Windows systems [7] | Windows, Linux x86, macOS beta [11] | Windows, macOS, Linux [12] | desktop Chrome, Edge, Opera [19] | not checked |
| Hardware | NPG Lite Beast over Bluetooth; simulator; LSL, BrainFlow and Chords USB adapters not tried with a device | Cyton, Cyton+Daisy, Ganglion [1] | over 30 devices [6] | not checked | most EEG hardware through LSL [11] | own drivers and LSL [12] | 10 USB boards; NPG Lite and EMG Band over Bluetooth [19] | Muse, Cyton and others [14] |
| Live traces and spectrum | yes | yes [1a] | not checked | not checked | yes, spectral analysis [11] | signal monitoring [12] | yes [19] | not checked |
| Guided experiments with a report | yes | not described in the pages read [1a] | P300, SSVEP and motor imagery demos [6] | P3 speller, stimulus, cursor tasks [7] | ERP and motor imagery pipelines [11] | stimulus API [12] | not described in the README [19] | yes, a library of experiments [14] |
| Neurofeedback | yes | focus widget [1a] | not checked | not checked | yes [11] | closed loop [12] | "Beta Candle" indicator [19] | not checked |
| LSL | in and out; loopback test only | yes [1] | not checked | not checked | yes [11] | yes [12] | not described in the README [19] | not checked |
| Recording format | own checksummed format; CSV, NPZ, EDF, BDF, BrainVision, EEGLAB, XDF import | CSV as .txt, BDF+ [1b] | OV, GDF, BrainVision, CSV; EDF write only (page from 2018) [6a] | not checked | not checked | HDF5 [12] | CSV [19] | not checked |
| Works without a device | yes, simulator | playback [1b] | sample recordings [6] | not checked | recorded data [11] | replay [12] | not described in the README [19] | not checked |
| Electrode check | by signal only: the board cannot measure impedance | impedance test [1a] | not checked | not checked | not checked | not checked | not described in the README [19] | not checked |

## Feature matrix: file formats and analysis

| | EEG Studio | MNE-Python | EEGLAB | Brainstorm |
|---|---|---|---|---|
| Live acquisition | yes | through MNE-LSL [4] | LSL viewer extension [8a] | not described in the page read [9a] |
| EDF, BDF | reads both, exports EDF | reads both, exports EDF [3a, 3b] | through plugins, not confirmed by name [8a] | reads both [9a] |
| BrainVision | reads and exports | reads and exports [3a, 3b] | BVA-io plugin [8b] | reads [9a] |
| XDF | reads one numeric stream with markers | no built-in reader, use pyxdf [3a] | xdfimport plugin [8a] | not checked |
| Independent component analysis | no | yes [3c] | yes [8] | yes [9a] |
| Source localisation | no; six electrodes are not enough | yes [3] | yes, DIPFIT [8b] | yes [9a] |
| Programming needed | no | Python | MATLAB, partly Octave [8] | no; a standalone build exists [9] |

## Strengths and gaps of EEG Studio

What it does well, compared with the pages read:

- One program covers electrode placement, the guided task, the recording, a versioned report and an independent test of a personal model.
- A model must pass on recordings it has never seen. Failed and interrupted attempts count, and negative results stay visible.
- Muscle and eye checks can reject a result that looks good.
- It says plainly what a six-channel board cannot show.

Where others are clearly ahead:

- **Hardware.** One real board against dozens. BrainFlow and LSL should close most of this gap.
- **Platforms.** Windows only.
- **Offline analysis.** MNE, EEGLAB, Brainstorm and FieldTrip are far deeper. EEG Studio should export to them, not compete with them.
- **Stimulus timing.** PsychoPy and BCI2000 are established tools. Our visual and audio latency is not measured with a sensor.
- **Evidence.** Those projects are cited in published research. EEG Studio is not, and no effect has been confirmed on personal recordings with it.
- **Calibration.** Values are ADC counts, not microvolts.

## What to reuse

| Need | Reuse | Why | Licence note |
|---|---|---|---|
| More boards | BrainFlow | dozens of boards, plus synthetic, playback and streaming boards [2a]. **NPG Lite is not in its list [2a]**, so our adapter stays | MIT |
| Exchange with other programs | LSL (`pylsl` or MNE-LSL) | used by OpenBCI GUI, NeuroPype, Timeflux, Chords-Python | liblsl MIT; check the wrapper |
| Export for research | EDF, BDF, BrainVision and BIDS | opens in MNE, EEGLAB and Brainstorm | formats are open |
| Reference results | MNE-Python, only in tests or benchmarks | independent check of spectra and ERPs | BSD-3-Clause |
| Heart signals | compare with NeuroKit2 | established R-peak methods | MIT |
| Open data | MOABB | already used for benchmarks | each dataset has its own terms |
| Precise stimuli | receive PsychoPy markers through LSL | no need to rebuild a stimulus engine | use as a separate program: GPL-3.0 |

Code under GPL or AGPL, or without a licence, is not copied into this repository. Ideas may be written again with a reference. Chords-Web has no licence file, so its code may not be copied at all.

## Sources

All read on 27 December 2026. Licence, release and last push come from the GitHub API and the LICENSE files.

- [1] <https://github.com/OpenBCI/OpenBCI_GUI> · [1a] <https://docs.openbci.com/Software/OpenBCISoftware/GUIWidgets/> · [1b] <https://docs.openbci.com/Software/OpenBCISoftware/GUIDocs/>
- [2] <https://github.com/brainflow-dev/brainflow> · [2a] <https://brainflow.readthedocs.io/en/stable/SupportedBoards.html>
- [3] <https://github.com/mne-tools/mne-python> · [3a] <https://mne.tools/stable/auto_tutorials/io/20_reading_eeg_data.html> · [3b] <https://mne.tools/stable/generated/mne.export.export_raw.html>  · [3c] <https://mne.tools/stable/generated/mne.preprocessing.ICA.html>
- [4] <https://github.com/mne-tools/mne-lsl>
- [5] <https://github.com/sccn/labstreaminglayer>, <https://github.com/sccn/liblsl>
- [6] <https://openvibe.inria.fr/features/> · [6a] <https://openvibe.inria.fr/supported-file-formats/>
- [7] <https://www.bci2000.org/mediawiki/index.php/Main_Page>, <https://www.bci2000.org/mediawiki/index.php/BCI2000_Binaries>
- [8] <https://github.com/sccn/eeglab> · [8a] <https://eeglab.org/tutorials/04_Import/Importing_Continuous_and_Epoched_Data.html> · [8b] <https://eeglab.org/plugins/>
- [9] <https://github.com/brainstorm-tools/brainstorm3> · [9a] <https://neuroimage.usc.edu/brainstorm/Introduction>
- [10] <https://github.com/fieldtrip/fieldtrip>
- [11] <https://www.neuropype.io/>, <https://www.neuropype.io/docs/>
- [12] <https://github.com/timeflux/timeflux>, <https://doc.timeflux.io/en/stable/>
- [13] <https://github.com/psychopy/psychopy>, <https://psychopy.org/hardware/index.html>
- [14] <https://github.com/NeuroTechX/EEG-ExPy>
- [15] <https://github.com/neuropsychology/NeuroKit>
- [16] <https://github.com/NeuroTechX/moabb>
- [17] <https://github.com/alexandrebarachant/muse-lsl>
- [18] Mind Monitor: the site refused automated reading, so only its FAQ link is given and no feature is stated.
- [19] <https://github.com/upsidedownlabs/Chords-Web>
- [20] <https://github.com/upsidedownlabs/Chords-Python>
- [21] <https://github.com/upsidedownlabs/CortEX>
- [22] <https://github.com/upsidedownlabs/Focion>, <https://github.com/upsidedownlabs/Cuboid>; code reading in [ECOSYSTEM_NPG_LITE.md](ECOSYSTEM_NPG_LITE.md)
