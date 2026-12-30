# Changelog

Dates are in ISO format. Versions follow the number in `eeg_studio/app.py`.

## Unreleased

## 0.1.0 Research Preview — 2026-12-30

First public release, under GPL-3.0-only.

### Added

- Windows installer that needs no terminal, administrator rights or internet connection. Updates keep the previous version for a return, and removal keeps recordings.
- English documentation: README, installation, contributing, security.
- Privacy audit for a future public release: `scripts/public_audit.py`.
- Optional sharing of the live signal through Lab Streaming Layer, off by default.
- 29 new experiments on attention, memory, errors, hearing, movement and spectra; 90 in total, 3 of them locked.
- Demo mode: a full synthetic recording and report without a board.
- Interface in English and Russian, with English voice prompts.
- Adapters for Lab Streaming Layer, BrainFlow and Chords boards on USB. Tested with synthetic and loopback data, not with real devices. They need `requirements-hardware.txt`.
- Import of BDF, BrainVision, EEGLAB and XDF files; export to EDF, BrainVision and BIDS.
- 3D head view with electrode positions.

### Changed

- The firmware wizard writes the official build only to a board it recognises as NPG Lite by its program and chip revision. A chip type and flash size are not enough.
- Imagined-movement experiments are no longer named as thought recognition.
- Spoken stimulus words use only a voice installed on the computer.
- The two experiments that play spoken words are locked: the studio cannot confirm that a word was heard.

## Before the first release

Internal work that is part of 0.1.0. It includes the live signal, 61 guided protocols, checksummed recordings, versioned reports, personal models with an independent test, neurofeedback, board checks and the recording explorer.
