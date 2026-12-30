# Contributing

**English** · [Русский](CONTRIBUTING.ru.md)

> Contributions are accepted under the project licence, [GPL-3.0-only](LICENSE). Sign off each commit (`git commit -s`) to certify the [Developer Certificate of Origin](https://developercertificate.org/).

## Ways to help

| You have | Useful contribution |
|---|---|
| An EEG board | a hardware report: model, firmware, what worked and what did not |
| Experience in EEG | a review of a protocol or its references; a correction with a source |
| Russian and English | better wording of interface texts |
| Python or JavaScript | a fix with a test, a [new experiment](docs/dev/CREATE_EXPERIMENT.md), a [device adapter](docs/dev/ADD_DEVICE.md) |

**Never post recordings, names, or screenshots with data of real people,** not even your own, in an issue or pull request. Use [synthetic examples](examples/README.md).

## Set up

Follow [Installation, from source](docs/INSTALL.md#from-source). Then work with a separate data folder and port, so that your own recordings stay safe:

```powershell
$env:EEG_STUDIO_DATA = "$env:TEMP\eeg-dev"; $env:EEG_STUDIO_PORT = "8790"
.venv\Scripts\python -m eeg_studio.app
```

## Checks

```powershell
.venv\Scripts\python -m pytest tests\test_core.py            # one file
.venv\Scripts\python -m pytest                               # everything
node --test tests/js/*.test.mjs                              # interface logic
.venv\Scripts\python scripts\gen_api_docs.py                 # after changing routes
.venv\Scripts\python scripts\gen_experiments_docs.py         # after changing protocols
.venv\Scripts\python scripts\gen_notices.py                  # after changing libraries
```

Tests refuse to run while the studio records from a real board. Look at interface changes in both themes at 2560×1440 and 3840×2160.

## Rules

- **Bug:** first a failing test, then a fix of the cause.
- **New protocol:** data in `eeg_studio/experiments/`, not a separate page or engine.
- **Report method:** changes only as a new version. Old reports are not rewritten, and thresholds are not tuned to a result.
- **Model:** never chosen with test recordings. Simulated signals, open datasets and recordings of people are not mixed.
- **Hardware facts and scientific claims:** only with a source. Unknown is written as unknown.
- **Protected parts:** do not weaken `eeg_studio/security.py`, `eeg_studio/control/mapper.py`, the battery rules or the admission rules of the lamp. Flickering stimuli stay locked.
- **Texts:** source strings are in Russian, with an English translation in `eeg_studio/locales/en/`. Use plain words and no emoji. Follow the [shared rules](docs/dev/INTERNATIONAL_CONTRACTS.md) (in Russian).
- **New library:** needs a reason, a compatible licence and an entry in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- **Other people's code:** GPL, AGPL and unlicensed code is not copied.
- **Never commit** recordings, participants' names, models, voice audio, keys or the `data/` folder.

Open an issue before a large proposal. It may have been considered and rejected already; new facts reopen the question.

## Pull requests

Keep one topic per pull request. Say what changed, why, and what you actually ran. "Not tested" is a perfectly good answer; a guess is not.

Everyone is expected to follow the [code of conduct](CODE_OF_CONDUCT.md). Report vulnerabilities as described in [SECURITY.md](SECURITY.md), not in a public issue.
