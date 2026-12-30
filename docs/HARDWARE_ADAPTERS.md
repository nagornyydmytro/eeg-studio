# Hardware adapters and file formats

EEG Studio is built around one board, the Upside Down Labs NPG Lite Beast (6 channels, 500 Hz, Bluetooth). Other devices and files enter through the same path: source, filter, recording, analysis, report.

**Only the NPG Lite Beast has been connected to this studio.** Everything else below was tested with synthetic, file or loopback data. Hardware acceptance of the Beast itself is still open; see [HARDWARE_CAPABILITIES.md](HARDWARE_CAPABILITIES.md).

## Status

| Device (id) | Channels, rate, unit | Software tested with | Physical board |
|---|---|---|---|
| NPG Lite Beast (`npg-lite-beast`) | 6, 500 Hz, ADC counts | firmware packet emulator | confirmed: reception, counter, reconnection |
| NPG Lite, 3 channels (`npg-lite-3ch`) | 3, 500 Hz, ADC counts | the same emulator, 3 channels | not verified |
| Chords firmware over USB (`chords-serial`) | 3 to 16, 250 or 500 Hz, ADC counts | virtual byte stream, pyserial loopback | not verified |
| Lab Streaming Layer (`lsl`) | reported by the sender | loopback on one computer | not verified |
| BrainFlow: OpenBCI, Muse and others (`brainflow`) | reported by BrainFlow, µV | BrainFlow synthetic and playback boards | not verified |

The last three need `requirements-hardware.txt`. Without a library the studio works as before and says which package is missing.

## Architecture audit

- `Source` (`eeg_studio/sources/base.py`) was already general: `start`, `stop`, `pull` returning samples, gaps, counters and epoch, plus `SourceInfo` with rate, channel count and unit. The hub, recorder, filters and exports take these values from the source.
- The board was assumed elsewhere: `kind == "npg"` decided whether a person might be wearing electrodes. It is now split. `hub.on_board` means any live physical device, so consent, safety and preparation apply to all of them. `hub.on_npg` means the NPG Lite, so thresholds measured in its ADC counts apply only to it.
- Real Windows control still accepts only `npg`. No adapter opens it.

## Write an adapter

Add one file to `eeg_studio/sources/community/` and send a pull request. The studio never downloads or installs adapters.

```python
from ..base import PullResult, Source, SourceInfo
from ..devices import DeviceSpec, need, register


class MyAmp(Source):
    def __init__(self, port):
        self.port = port
        self.info = SourceInfo(kind="other", name="My amplifier", fs=250.0, n_channels=8, unit="мкВ", simulated=False)
        self.channel_names = ["Fp1", "Fp2", "C3", "C4", "P7", "P8", "O1", "O2"]  # optional

    async def start(self):
        serial = need("serial", "pyserial")  # optional library, imported here and not at the top
        ...

    async def stop(self): ...

    def pull(self) -> PullResult: ...  # everything since the last call; must not block


register(DeviceSpec(
    id="my-amp", name="My amplifier", transport="serial", channels=8, rates=(250.0,), unit="мкВ", uv_per_unit=1.0,
    reference="linked ears", capabilities=("battery",), library="serial", package="pyserial",
    options=({"id": "port", "title": "Порт"},), software="recorded byte stream", source="https://...", licence="MIT"),
    lambda options: MyAmp(options["port"]))
```

Rules:

- `unit="мкВ"` only if the scale is documented by the manufacturer or reported by the device. Otherwise say what the numbers are, for example `отсч. АЦП, MY-AMP`. The board name keeps counts of different boards apart in models and reports.
- Report losses as `GapRecord`. Use `lost=None, certain=False` when the number is unknown. Never fill gaps.
- `physical` stays `not_verified` until someone has recorded with the real device and attached the evidence.
- Raise `DeviceError` with a sentence the user can act on.
- Limits: 1 to 64 channels, 100 to 4000 Hz, at most 40 000 values per second.
- Interface strings are Russian in code; add English to `eeg_studio/locales/en/hardware.json`.

## Notes on the adapters

**Chords.** The packet is `C7 7C`, counter, two bytes per channel (high byte first), `01`. Checked against [Chords-Arduino-Firmware](https://github.com/upsidedownlabs/Chords-Arduino-Firmware) at commit 8562ae8 (GPL-3.0) and [Chords-Python](https://github.com/upsidedownlabs/Chords-Python) at commit c2b8b03 (MIT). No code was copied. The two disagree on the STM32G4 rate (250 and 500 Hz); the studio follows the firmware. A USB board joins the person to the computer, so recording is refused while the laptop is on mains power.

**LSL in.** Microvolts are used only if the sender names volts for every channel. LSL has no packet counter, so only a timestamp jump over 0.5 s is recorded as a gap.

**LSL out.** Off by default, because the stream is visible on the local network. It carries the unfiltered signal with its unit. Task labels are not sent, since they would reveal answers in blind checks.

**BrainFlow.** Exact loss counting works for Cyton and the synthetic board, whose counters are known to run 0 to 255. Other boards show gaps by timestamps only. The Hardware screen lists 12 choices.

## Files

| Format | Read | Write | Compared with |
|---|---|---|---|
| EDF, EDF+C, EDF+D | yes | EDF+C, EDF+D | MNE, pyEDFlib, PhysioNet files |
| BDF, BDF+ | yes | no | MNE, pyEDFlib |
| BrainVision (INT_16, INT_32, IEEE_FLOAT_32; multiplexed, vectorized) | yes | yes | MNE, pybv |
| EEGLAB `.set`, `.fdt` (MATLAB 5) | yes | no | MNE |
| XDF (one numeric stream and markers) | yes | no | pyxdf |
| CSV with rate, unit and column mapping | yes | yes | own round trip |
| BIDS folder | yes | one recording, BrainVision inside | own round trip; the BIDS validator was not run |

- Imported files get `source_kind = dataset`, need a licence and an origin, and never mix with personal recordings. File gaps stay gaps.
- ADC counts are exported as `counts`, in BIDS as `n/a`. No microvolts are invented.
- EDF has fixed-length records. The end of a segment before a known loss is padded and marked `EEG Studio: no data`; the studio removes the padding on import. After a gap of unknown length, file time is nominal.
- EDF rounds fractional microvolts to 16 bits. BrainVision keeps them exactly.
- Files with channels at different rates are refused, not resampled. MATLAB 7.3 `.set`, `.xdfz` and text BrainVision are refused with an explanation.
- Limits: 1 GB per file, 100 MB per table, 512 channels, 200 million values. The device limit of 64 channels does not apply to files.

## What remains fixed

- The simulator has 6 channels at 500 Hz by default.
- Quality thresholds (`eeg_studio/sigdiag.py`, `eeg_studio/prep.py`) are in NPG Lite ADC counts. Other devices get general checks: flat, saturated, much quieter or louder than the rest, mains. An empty input is not recognised, and the experiment does not pause by itself when contact is lost.
- Montage pictures, sockets and switches show the NPG Lite. With another device, a montage is matched by electrode names if the device reports them, otherwise by channel order.
- The hardware check screen, its 500 Hz clock check and automatic reconnection work only with NPG Lite.
- The imagery lamp, live neurofeedback and imagery control in the playground refuse other devices, because their models and limits were made on this board.
- Experiments need at least 200 Hz: reports measure muscle activity at 55 to 95 Hz. Slower devices can only make plain recordings.
- The mains filter is 50 Hz by default.

## Check with real libraries

`scripts/check_hardware_optional.py` runs in a separate environment; its header gives the commands. It uses no Bluetooth and no real board.
