# First connection of the NPG Lite Beast

**English** · [Русский](FIRST_CONNECTION.md)

> **Battery only while anything is on the body.** While electrodes are on the skin, USB and the charger are disconnected from the board. The board is not a medical device. Do not use it with a pacemaker or another implanted device, on damaged skin, or with a damaged battery.

The full path from a new board to a finished report has not yet been accepted on real hardware: see [limitations](LIMITATIONS.en.md).

## 1. Firmware

The studio needs the official Chords firmware with Bluetooth (`Chords-NPG-LITE-BLE-ESP32C6`, version 1.0.0 was checked). If all LEDs cycle through rainbow colours and the board is not found, another program is installed.

Open **Hardware** → **First connection**. Over a USB cable the wizard reads which program is on the board, saves a copy of its memory and, after you confirm, writes the official build. The previous program can be restored on the same screen. No electrodes may be on the body at that time.

The official build is written only when the board itself confirms that it is an NPG Lite: its memory holds a known program (the factory one or a Chords 1.0.0 build for NPG Lite), and the chip is the revision the procedure was checked on (ESP32-C6FH4 v0.2). An ESP32-C6 with 4 MB of flash is not enough. The revision of the circuit board cannot be read by software. If the model is not confirmed, the wizard saves a copy and writes nothing but that copy; update such a board with the manufacturer's tool.

The studio downloads the board program and the writing tool (69 MB together) from the official GitHub pages when you press the button, and checks their checksums. The wizard works on Windows. **It has only been tested with a simulated board, never on a real one.**

## 2. Link without electrodes

1. Charge the board, unplug USB, switch the board on and Bluetooth on in Windows. LED 1 is red: the board is waiting.
2. In the studio open **Hardware** and press **Connect the board**. The name starts with `NPG-Lite-6CH`.
3. The LED turns blue and six channels appear. Without electrodes they carry noise and mains interference; this is normal.
4. Look at lost samples: they should stay below 1 %.

**Hardware** → **Board check** tests the link (**Bluetooth link**) and each input by touch (**All six inputs**).

## 3. The simplest montage: three electrodes

| Electrode | Socket |
|---|---|
| forehead, middle (Fpz) | `A0P` |
| behind the left ear | `A0N` |
| behind the right ear | `REF` |

Set the `A0` switch on the underside of the VibZ+ to `A0N`, which gives the channel its own minus. To use several electrodes with a common minus, set the switches of those channels to `CN` and connect the minus to `CN`. The program cannot see the switches.

Wipe the skin, let it dry and press the gel electrodes on. Under hair you need a cup electrode with paste. The studio draws the exact montage for each experiment.

## 4. First experiment

Open **Experiments** → **Alpha rhythm** → **Prepare**. The wizard leads through consent, wires, safety and a signal check. The recording takes about four minutes: eyes open and eyes closed, three times.

With good contact a rhythm near 10 Hz usually grows when the eyes close. It is weaker on the forehead than at the back of the head, and not visible in everyone. No growth says nothing about health.

## 5. If something is wrong

| What you see | What to check |
|---|---|
| The board is not found | charge, Bluetooth, firmware; close Chords-Web, because the board keeps one connection |
| A channel "does not feel the body" | electrode, wire, the channel switch, `REF` and the minus |
| Strong 50 Hz interference | move away from cables, unplug the laptop charger, press `REF` |
| Channel 6 is silent | on the board that was checked, input `A5P` did not respond to touch; use montages with up to five electrodes |
| Lost samples | bring the board closer, remove other Bluetooth devices |

What is known about the board and what the manufacturer does not publish: [HARDWARE_CAPABILITIES.md](HARDWARE_CAPABILITIES.md) (in Russian).
