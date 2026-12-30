# Add a device

The full guide, with an example adapter and the status of every device: [HARDWARE_ADAPTERS.md](../HARDWARE_ADAPTERS.md).

In short:

1. **First try what exists.** If the device already sends data through Lab Streaming Layer or is supported by BrainFlow, no new driver should be needed.
2. **Otherwise write a source.** Add one file to `eeg_studio/sources/community/` with a subclass of `Source` from `eeg_studio/sources/base.py`: `start()`, `stop()` and `pull()`, which returns everything received since the last call as a `PullResult`.
3. **Describe it honestly in `SourceInfo`.** `unit` says whether values are microvolts or ADC counts. `hardware_verified` stays `False` until a person has recorded with the real device. `simulated=True` for anything synthetic.
4. **Report losses.** Missing samples become a gap in `gaps`. They are never filled in.
5. **Do not invent parameters.** Gain, bandwidth and delay need a source, otherwise they are unknown.
6. **Test with recorded or generated packets:** normal data, a lost packet, a reconnection, a malformed packet.

Electrical safety comes first. For a device connected by cable to a computer, find the manufacturer's statement on isolation before anyone wears electrodes.

A device appears as "supported" in the README only after a real recording. Please send a hardware report with the model, firmware and result, without the recording itself.
