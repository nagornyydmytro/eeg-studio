# Limitations

**English** · [Русский](LIMITATIONS.md)

Sources: [what the board can do](HARDWARE_CAPABILITIES.md), [check of the methods](BCI_METHODS_EVIDENCE.md) (both in Russian).

## The main points

- **Control by imagined movement is not confirmed.** There is no confirmed result on a person. High accuracy on training recordings proves nothing: only an independent test on new trials counts.
- **No hypothesis is confirmed on personal recordings:** 0 of 8 scientific stages.
- **Hardware acceptance is not finished:** 0 of 8 stages.
- **Most experiments have never been run with a person.** Their reports were checked on synthetic data and a board emulator: that checks the program, not the phenomenon.

## Hardware

| What | Limitation |
|---|---|
| Units | ADC counts. The gain of this board revision has not been measured, so there are no microvolts |
| Channels 1–3 and 4–6 | the amplifiers may differ; do not compare their amplitudes without a check |
| Channel 6 | on the board that was checked, the input did not respond to touch |
| Bandwidth and noise | not published by the manufacturer |
| Simultaneity | channels are sampled in turn, about 1.4 ms from the first to the sixth (calculated) |
| Event timing | computer clock; the full delay from brain to screen is not measured. Auditory responses need a separate sound check |
| Electrode impedance | the board does not measure it; contact is judged from the signal |
| Long recording | four hours from the board have not been checked |
| Several signals at once | EEG together with muscle or heart signals is disabled |
| Electrical safety | no isolation is claimed; battery only while on the body |
| Firmware wizard | tested with a simulated board only |

## Methods

- **Few electrodes.** Six points cannot locate a source in the brain. On open recordings of 53 people, two electrodes give on average 60–66 % for rest against imagined hand movement, where guessing gives 50 %.
- **A label is a task.** The program knows what a person was asked to do, not what they thought.
- **Muscles, eyes and alertness** can create a difference without the intended brain activity. The checks catch part of such cases. Without a forehead electrode closed eyes cannot be told apart, so the lamp does not unlock without it. Even with it the control is not absolute: on synthetic data with forehead alpha changed by 40 %, all 24 recordings were rejected, at 20 % 22 of 24, at 10 % only 10 of 24. So the studio says "no clear signs found", not "ruled out". Narrow-band muscle tension without frequencies above 55 Hz may also go unnoticed in neurofeedback. Arm and leg muscles are not measured.
- **The order of tasks** in the lamp is predictable, so shifts of attention may coincide with it.
- **One recording proves nothing.** Repeat on different days, with data the model has never seen.
- **Recording explorer and voice prompts.** Spectral reports and model training skip the part of a segment where the voice speaks. Blink, eye-movement and evoked-response reports count from the command by design, and so do the explorer views of evoked response and rhythm suppression; condition spectra skip only half a second. All of these can include the voice. In a recording made with voice prompts, a difference between classes there may come from hearing the words, not from the task.
- **Imagery and inner speech** are told apart only as a choice between a few instructed options, if at all. Arbitrary thoughts cannot be read.
- **Heart and muscle** measures come from one non-standard lead and are relative. They say nothing about health.
- **Neural networks** showed no advantage on personal data and do not drive the lamp.

## Program

- Built and tested on one computer with Windows 11. A clean Windows, a power cut during recording and screen readers have not been tested.
- One user, no passwords and no encryption: [SECURITY.md](../SECURITY.md).
- Real Windows actions, P300, SSVEP and tactile experiments are disabled.
- The two experiments that play spoken words are locked: the studio cannot confirm that a word was heard.
- The interface is in English and Russian. The Russian voice is not part of the repository or the installer, and most of the detailed documents are only in Russian.
- Adapters for LSL, BrainFlow and Chords boards on USB have not been tested with real devices and need an installation from source: [HARDWARE_ADAPTERS.md](HARDWARE_ADAPTERS.md).
- The installer and the program are not signed.
