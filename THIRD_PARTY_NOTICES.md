# Third-party components and terms

Checked on 29 December 2026. This is not legal advice. The project itself is licensed under [GPL-3.0-only](LICENSE).

**What the repository contains:** our own code, texts, screenshots and drawings, English voice prompts, one derived icon and one licence text for the installer. Libraries, fonts, model weights, EEG datasets, Russian voice audio and the manufacturer's pictures are not included. Users install or download them.

## Derived work in the repository

**Icon `gear` in `web/js/icons.js`** is a changed copy of `settings` from [Feather](https://github.com/feathericons/feather), MIT licence:

```text
The MIT License (MIT)

Copyright (c) 2013-2023 Cole Bemis

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The other icons were compared with Feather and Lucide, and no notable matches were found. The logo and the program icon are our own.

## Python libraries of the main program

Versions come from `requirements-lock.txt`, licences from the metadata of the installed packages. The table is written by `scripts/gen_notices.py`.

<!-- packages: scripts/gen_notices.py -->
| Package | Version | Licence (from package metadata) | Licence files | In the installer |
|---|---|---|---|---|
| [annotated-doc](https://pypi.org/project/annotated-doc/) | 0.0.7 | MIT | 1 | yes |
| [annotated-types](https://pypi.org/project/annotated-types/) | 0.8.0 | MIT | 1 | yes |
| [anyio](https://pypi.org/project/anyio/) | 4.16.0 | MIT | 1 | yes |
| [array-api-compat](https://pypi.org/project/array-api-compat/) | 1.16.0 | MIT | none | yes |
| [array-api-extra](https://pypi.org/project/array-api-extra/) | 0.12.0 | MIT | 1 | yes |
| [bleak](https://pypi.org/project/bleak/) | 3.1.0 | MIT | 1 | yes |
| [certifi](https://pypi.org/project/certifi/) | 2026.11.20 | MPL-2.0 | 1 | no, tests only |
| [click](https://pypi.org/project/click/) | 8.5.1 | BSD-3-Clause | 1 | yes |
| [cloudpickle](https://pypi.org/project/cloudpickle/) | 3.1.3 | BSD-3-Clause | 1 | yes |
| [colorama](https://pypi.org/project/colorama/) | 0.4.6 | BSD License | 1 | no, tests only |
| [contourpy](https://pypi.org/project/contourpy/) | 1.4.0 | BSD-3-Clause | 1 | yes |
| [cycler](https://pypi.org/project/cycler/) | 0.12.1 | BSD License | 1 | yes |
| [fastapi](https://pypi.org/project/fastapi/) | 0.168.0 | MIT | 1 | yes |
| [fonttools](https://pypi.org/project/fonttools/) | 4.69.1 | MIT | 2 | yes |
| [h11](https://pypi.org/project/h11/) | 0.16.0 | MIT | 1 | yes |
| [httpcore](https://pypi.org/project/httpcore/) | 1.0.9 | BSD-3-Clause | 1 | no, tests only |
| [httptools](https://pypi.org/project/httptools/) | 0.9.0 | MIT | 3 | yes |
| [httpx](https://pypi.org/project/httpx/) | 0.29.0 | BSD-3-Clause | 1 | no, tests only |
| [idna](https://pypi.org/project/idna/) | 3.22 | BSD-3-Clause | 1 | yes |
| [iniconfig](https://pypi.org/project/iniconfig/) | 2.3.1 | MIT | 1 | no, tests only |
| [joblib](https://pypi.org/project/joblib/) | 1.6.0 | BSD-3-Clause | 1 | yes |
| [kiwisolver](https://pypi.org/project/kiwisolver/) | 1.5.1 | BSD License | 1 | yes |
| [matplotlib](https://pypi.org/project/matplotlib/) | 3.11.2 | Python Software Foundation License | 1 | yes |
| [narwhals](https://pypi.org/project/narwhals/) | 2.31.0 | MIT | 1 | yes |
| [numpy](https://pypi.org/project/numpy/) | 2.5.5 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | 17 | yes |
| [opentelemetry-api](https://pypi.org/project/opentelemetry-api/) | 1.46.1 | Apache-2.0 | 1 | yes |
| [packaging](https://pypi.org/project/packaging/) | 26.4 | Apache-2.0 OR BSD-2-Clause | 3 | yes |
| [pillow](https://pypi.org/project/pillow/) | 13.0.0 | MIT-CMU | 1 | yes |
| [pluggy](https://pypi.org/project/pluggy/) | 1.7.0 | MIT | 1 | no, tests only |
| [pydantic](https://pypi.org/project/pydantic/) | 2.14.4 | MIT | 1 | yes |
| [pydantic_core](https://pypi.org/project/pydantic_core/) | 2.50.5 | MIT | 1 | yes |
| [Pygments](https://pypi.org/project/Pygments/) | 2.21.0 | BSD-2-Clause | 1 | no, tests only |
| [pyparsing](https://pypi.org/project/pyparsing/) | 3.3.3 | MIT | 1 | yes |
| [pyriemann](https://pypi.org/project/pyriemann/) | 0.12 | BSD (3-clause) | 1 | yes |
| [pytest](https://pypi.org/project/pytest/) | 9.2.0 | MIT | 1 | no, tests only |
| [pytest-asyncio](https://pypi.org/project/pytest-asyncio/) | 1.5.0 | Apache-2.0 | 1 | no, tests only |
| [python-dateutil](https://pypi.org/project/python-dateutil/) | 4.0.0 | BSD-3-Clause | 1 | yes |
| [python-dotenv](https://pypi.org/project/python-dotenv/) | 1.2.4 | BSD-3-Clause | 1 | yes |
| [PyYAML](https://pypi.org/project/PyYAML/) | 6.0.4 | MIT | 1 | yes |
| [scikit-learn](https://pypi.org/project/scikit-learn/) | 1.10.0 | BSD-3-Clause | 1 | yes |
| [scipy](https://pypi.org/project/scipy/) | 1.18.1 | BSD License | 1 | yes |
| [starlette](https://pypi.org/project/starlette/) | 1.10.0 | BSD-3-Clause | 1 | yes |
| [threadpoolctl](https://pypi.org/project/threadpoolctl/) | 3.8.0 | BSD-3-Clause | 1 | yes |
| [typing-inspection](https://pypi.org/project/typing-inspection/) | 0.4.5 | MIT | 1 | yes |
| [typing_extensions](https://pypi.org/project/typing_extensions/) | 4.16.0 | PSF-2.0 | 1 | yes |
| [tzdata](https://pypi.org/project/tzdata/) | 2026.6 | Apache-2.0 | 2 | yes |
| [uvicorn](https://pypi.org/project/uvicorn/) | 0.56.0 | BSD-3-Clause | 1 | yes |
| [watchfiles](https://pypi.org/project/watchfiles/) | 1.3.0 | MIT | 1 | yes |
| [websockets](https://pypi.org/project/websockets/) | 17.4 | BSD-3-Clause | 1 | yes |
| [winrt-runtime](https://pypi.org/project/winrt-runtime/) | 4.2.1 | MIT | 1 | yes |
| [winrt-Windows.Devices.Bluetooth](https://pypi.org/project/winrt-Windows.Devices.Bluetooth/) | 4!10.0.28000.2957 | MIT | 1 | yes |
| [winrt-Windows.Devices.Bluetooth.Advertisement](https://pypi.org/project/winrt-Windows.Devices.Bluetooth.Advertisement/) | 4!10.0.28000.2957 | MIT | 1 | yes |
| [winrt-Windows.Devices.Bluetooth.GenericAttributeProfile](https://pypi.org/project/winrt-Windows.Devices.Bluetooth.GenericAttributeProfile/) | 4!10.0.28000.2957 | MIT | 1 | yes |
| [winrt-Windows.Devices.Enumeration](https://pypi.org/project/winrt-Windows.Devices.Enumeration/) | 4!10.0.28000.2957 | MIT | 1 | yes |
| [winrt-Windows.Devices.Radios](https://pypi.org/project/winrt-Windows.Devices.Radios/) | 4!10.0.28000.2957 | MIT | 1 | yes |
| [winrt-Windows.Foundation](https://pypi.org/project/winrt-Windows.Foundation/) | 4!10.0.28000.2957 | MIT | 1 | yes |
| [winrt-Windows.Foundation.Collections](https://pypi.org/project/winrt-Windows.Foundation.Collections/) | 4!10.0.28000.2957 | MIT | 1 | yes |
| [winrt-Windows.Storage.Streams](https://pypi.org/project/winrt-Windows.Storage.Streams/) | 4!10.0.28000.2957 | MIT | 1 | yes |
<!-- /packages -->

`array-api-compat` ships without a licence file. Its MIT text is in `packaging/licenses/array-api-compat.txt`.

## What the Windows installer adds

| Component | Terms | Where the text is |
|---|---|---|
| Python 3.12 embeddable package, with OpenSSL, SQLite, libffi and others | PSF licence and the licences of its parts | `python/LICENSE.txt` in the installed version |
| OpenBLAS and GCC runtime inside NumPy and SciPy | BSD-3-Clause; GPL-3.0 with the GCC Runtime Library Exception | licence files of NumPy and SciPy in `lib/` |
| Microsoft Visual C++ runtime files inside NumPy, scikit-learn and Python | Microsoft redistributable terms | the packages above |
| Inno Setup 7 installer module | [Inno Setup licence](https://jrsoftware.org/files/is/license.txt) | the link |

Every library keeps its own licence files in `lib/*.dist-info`. Before a public release, someone should read this list against the finished installer once more.

## Optional libraries for other devices

Listed in `requirements-hardware.txt`. Not part of the installer.

| Library | Licence |
|---|---|
| pylsl, with liblsl inside | MIT |
| BrainFlow | MIT; for some boards the package contains closed manufacturer libraries |
| pyserial | BSD-3-Clause |

## Optional `.venv-ml` environment

Not part of the installer. Versions are in `requirements-ml-lock.txt`; licences were read from package metadata on 25 December 2026.

| Licence | Packages |
|---|---|
| BSD | torch, fsspec, httpcore2, httpx2, Jinja2, MarkupSafe, mpmath, networkx, sympy |
| Apache-2.0 | hf-xet, huggingface_hub, kernels, safetensors, tokenizers, transformers, regex (with CNRI-Python) |
| MIT | filelock, markdown-it-py, mdurl, rich, setuptools, tomlkit, truststore, typer |
| ISC | shellingham |
| MPL-2.0 and MIT | tqdm |

The other packages there are the same as in the main program. PyTorch builds with CUDA contain closed NVIDIA components with their own terms: do not redistribute them without a separate check.

## Model weights, downloaded by the user

| Model | Terms | Note |
|---|---|---|
| [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) | OpenAI CLIP code is MIT; the weights page states **no licence** | its model card puts any deployment out of scope; research only |
| [DINOv2-small](https://huggingface.co/facebook/dinov2-small) | Apache-2.0 | |
| [Whisper-tiny](https://huggingface.co/openai/whisper-tiny) | Apache-2.0 on the weights page | |
| LaBraM, BIOT, EEGPT | not installed, licences not checked | only mentioned in code |

## Datasets, not in the repository

| Dataset | Terms | Used in |
|---|---|---|
| [EEG Motor Movement/Imagery, PhysioNet](https://physionet.org/content/eegmmidb/1.0.0/), G. Schalk, 2009, doi:10.13026/C28G6P | ODC-BY 1.0, attribution required; also cite Schalk et al., 2004 (BCI2000) and the PhysioNet article | summary numbers in `docs/BCI_METHODS_EVIDENCE.md` |
| [AlexMI, Zenodo 806023](https://zenodo.org/records/806023), Alexandre Barachant | CC BY-SA 4.0: adapted **data** must be shared under the same terms | the same |

The repository holds summary accuracy figures only.

## Voice

**English.** The phrases in `assets/voice-en` were made on the developer's computer with the open model [Kokoro-82M v1.0](https://huggingface.co/hexgrad/Kokoro-82M) (hexgrad, Apache-2.0) through [kokoro-onnx](https://github.com/thewh1teagle/kokoro-onnx) (MIT). They are part of the repository and the installer; the model itself is not.

**Russian.** Prepared phrases use an ElevenLabs voice. They live in the data folder and are **not part of the repository or the installer**. Under its [terms](https://elevenlabs.io/terms-of-use) and [use policy](https://elevenlabs.io/use-policy) of 9 October 2026, the free plan allows non-commercial use only, output may not be passed on under freer terms, and it may not be used to train models.

So the audio files must not be published. Users can generate their own phrases or use the Windows voice. Files made with the Windows voice should not be distributed either: the rights were not checked.

## Fonts

No font files are included. The interface uses Segoe UI and Cascadia if they are installed. PNG and PDF reports use Segoe UI, or DejaVu Sans from Matplotlib. PDF files embed the letters they use. Do not add PDFs with Segoe UI to the repository, because its embedding terms were not checked.

## Board and manufacturer

Upside Down Labs, NPG Lite, Beast, VibZ+ and Chords are names of their owners. The project is not affiliated with them.

- **Chords-Arduino-Firmware is GPL-3.0.** No firmware file is in the repository. The adapter `eeg_studio/sources/npg_lite.py` was written from its source text and documentation: identifiers and packet format match, and project notes say that no code was copied. The owner must confirm this before choosing a licence other than GPL-3.0.
- **Firmware wizard** (`eeg_studio/firmware.py`). It downloads the official Chords v1.0.0 build and esptool 5.7.0 (Espressif, GPL-2.0-or-later) from their GitHub releases when the user presses the button, checks pinned SHA-256 sums and runs esptool as a separate program. Neither file is distributed with EEG Studio. GPL-3.0 allows redistributing the firmware, but only together with its source code.
- **Photographs and drawings of the manufacturer** are © Upside Down Labs with no stated licence. None are included, and none may be added without permission.

## Never publish

1. Recordings of people, their reports, and models trained on them.
2. ElevenLabs and Windows voice audio, and the voice service key. The English set in `assets/voice-en` may be published.
3. Model weights and recordings from other datasets.
4. Firmware: the factory image (rights unknown), or Chords without following GPL-3.0.
5. Photographs and drawings of the manufacturer.
