# Roadmap

This is a list of intentions, not promises. There are no dates.

## Before a public release

- Hardware acceptance and research with participants (planned from January 2027).
- Finish the hardware acceptance of NPG Lite Beast with physical checks.
- Test the installer on a clean Windows 11.
- Try the unreleased features in the [changelog](CHANGELOG.md) with people who did not build them.

## Next

- Try the Lab Streaming Layer, BrainFlow and Chords adapters with real devices, each confirmed on real hardware before it is listed as supported.
- Compare spectra and evoked responses with MNE-Python on the same files.
- Measure stimulus and sound latency with a sensor. Until then, evoked response times are based on software markers.
- Calibrate to microvolts, if the board's gain can be measured.
- Translate the remaining documents into English.
- Move from Python 3.12 to a version that still gets Windows builds with security fixes.

## Later, if someone needs it

- Linux and macOS: [what is missing](docs/dev/PLATFORMS.md).
- A signed installer. Certificates cost money, and the project budget is zero.

## Not planned

- Diagnosis, disease probabilities or invented norms.
- A cloud service, accounts or telemetry.
- Claims of mind reading.
- Flickering stimuli, unless the owner approves a safety protocol.
