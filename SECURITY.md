# Security

**English** · [Русский](SECURITY.ru.md)

## Report a vulnerability

Report privately through [GitHub private vulnerability reporting](https://github.com/nagornyydmytro/eeg-studio/security/advisories/new). Do not open a public issue for a vulnerability.

Please describe the version, the steps and the effect. Do not attach recordings of people, keys or files from the data folder. The diagnostics page in Settings contains no names and no signal.

Only the latest version receives fixes.

## What the program protects against

| Threat | Protection |
|---|---|
| Access from the network | the server listens on `127.0.0.1` only. Sending the live signal through Lab Streaming Layer is off by default; when on, others on the local network can see it |
| Another website in the browser | `Host` and `Origin` checks, a session key on `/api` and `/ws`, JSON bodies only |
| An accidental Windows action | real control is off; it needs a confirmed board, a live signal, a tested personal model and an emergency key |
| A replaced model file | only models created by this installation are loaded |
| Loss of a recording | checksums, recovery after a crash, daily backups |

**Your data.** Recordings, profiles and reports stay in the local data folder and never enter Git. The program has no telemetry and downloads no datasets by itself. Two actions use the internet, only when you press the button: generating new Russian voice phrases sends the instruction text, and the firmware wizard downloads two files from GitHub. Neither sends recordings or participant details. Copies of the board memory and the board address stay in the data folder. Demo mode uses a simulated signal, kept apart from recordings of people.

What was reviewed and which defects were fixed: [docs/SECURITY_AUDIT.md](docs/SECURITY_AUDIT.md) (in Russian).

## What it does not protect against

- **Another person using the same computer account.** There are no passwords, and the data folder is not encrypted.
- **Malicious software running under your account.** It can read the recordings.
- **Lost backups.** They are not encrypted either.
- **A changed installer.** The installer is not signed by a publisher. Compare its SHA-256 checksum with the release page.

## Safety of people

The board is not a medical device, and its maker does not claim galvanic isolation. Unplug USB and the charger while electrodes touch the body. Do not use it with a pacemaker or another implanted device. Connection order: [docs/FIRST_CONNECTION.md](docs/FIRST_CONNECTION.md) (in Russian).

EEG recordings are sensitive personal data. Do not publish them without the person's separate consent.
