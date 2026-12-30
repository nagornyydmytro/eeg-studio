# Create an experiment

A protocol is data. You describe the tasks, timing, electrodes and report method; the catalogue, guided wizard, recording, voice prompts and report pick it up. There is no separate page to build. The Python code on this page is run by `tests/test_oss_docs.py`.

Read the [shared rules](INTERNATIONAL_CONTRACTS.md) (in Russian) first. Source strings are in Russian, and every new string needs an English translation in `eeg_studio/locales/en/`.

## 1. Decide before you write code

- **Question.** What two states or events are compared?
- **Evidence.** At least one published source with a checked DOI or PMID. Put it in `eeg_studio/research/refs_<area>.json`, then list its key in `refs`.
- **Six channels at most.** Is the effect visible at those positions? Say so in the limits if it usually needs more.
- **Confounds.** What else differs between the conditions: eyes, muscles, order, fatigue?
- **Rule for the verdict.** Fix thresholds now, not after seeing data.

Not accepted: flickering stimuli, diagnosis or disease probabilities, invented norms.

## 2. Describe the protocol

Add it to `PROTOCOLS` in a file under `eeg_studio/experiments/`, for example `library_cog.py`.

```python
from eeg_studio.experiments.library import C, Protocol

EXAMPLE = Protocol(
    "example_gaze", "basic", "Точка и комната", "Взгляд в одну точку и спокойный осмотр комнаты.",
    "Сядьте удобно и расслабьте лицо. По команде смотрите в точку или спокойно осматривайте комнату.",
    [C("fixate", "Точка", "Смотрите в точку", "target"), C("look", "Комната", "Осмотрите комнату", "eye")],
    ["Oz"], trials_per_class=6, cue_s=10.0, rest_s=3.0, prep_s=10.0, order="fixed",
    include_none=False, trainable=False, rest_jitter=0.0,
    study=("calibration", "physical_cued"), method="example_ratio", montages=["eeg1_oz"],
    card={
        "what": "Как меняется альфа-ритм на затылке, когда вы смотрите в одну точку или осматриваете комнату.",
        "why": "Пример для разработчиков. В настоящем опыте здесь обоснование со ссылкой на источник.",
        "expect": "Отчёт сравнит мощность 8–13 Гц в двух заданиях.",
        "limits": ["Движения глаз отличаются между заданиями и сами меняют сигнал."],
        "conduct": ["Поставьте электрод Oz.", "Следуйте командам на экране."],
        "sources": [],
    },
)
```

| Field | Meaning |
|---|---|
| first two values | permanent id and category. Never reuse or rename an id: recordings refer to it |
| `C(id, label, cue, icon)` | one task: its name on screen and its command |
| `cue_s`, `rest_s`, `trials_per_class` | timing in seconds and the number of repetitions |
| `order` | `"fixed"` or `"random"`. A fixed order can mix the effect with fatigue |
| `include_none=False` | rest is not a class of its own |
| `trainable=False` | the recording is not offered for model training |
| `montages` | wiring schemes from `guides.MONTAGES`; the first is the default |
| `method` | the report method, see the next step |
| `card` | texts of the catalogue card. State the limits plainly |

Do not change existing protocols: the meaning of old recordings depends on them, and a test compares their hashes. Make a new id instead.

## 3. Add a report method, if you need one

`method="bands"` gives a neutral description of rhythms, and often that is enough. A method of your own is a function registered in `cog_methods.py` or `neuro_methods.py`:

```python
import numpy as np


def example_ratio(d: dict) -> dict:
    """d: x (samples × channels), fs, segs (cls, phase, a, b), breaks."""
    from eeg_studio import analysis as A  # inside the function: analysis imports this module
    q = PARAMS["example_ratio"]
    y = A._filt(d["x"][:, :1], d["fs"], *q["band_hz"], d["breaks"])[:, 0]
    skip = int(q["skip_s"] * d["fs"])
    power = {c: [float(np.mean(y[s["a"] + skip:s["b"]] ** 2)) for s in d["segs"] if s["cls"] == c and s["phase"] == "cue" and s["b"] - s["a"] > 2 * skip]
             for c in ("fixate", "look")}
    if min(map(len, power.values())) < q["min_trials"]:
        raise A.AnalysisError("слишком мало пригодных повторений")
    ratio = float(np.median(power["look"]) / np.median(power["fixate"]))
    return {"metrics": {"example_ratio": ratio}, "notes": [], "epochs": {},
            "verdict": ("described", "Мощность альфа-ритма измерена", f"Отношение «комната / точка»: {A.ru(ratio, 2)}.")}


METHODS = {"example_ratio": 1}
PARAMS = {"example_ratio": {"band_hz": [8, 13], "skip_s": 1.0, "min_trials": 4}}
FN = {"example_ratio": example_ratio}
METRICS = {"example_ratio": ("Альфа: комната / точка", "раз", True)}
MAIN = {"example_ratio": "example_ratio"}
REPORTS = {"example_ratio": "мощность альфа-ритма в двух заданиях"}
```

- The verdict level is `clear`, `weak`, `absent`, `described` or `insufficient`. Use `described` when nothing was tested statistically.
- Compare trials, not single samples. Samples inside one trial depend on each other.
- Test several channels or bands? Correct for it, for example with `analysis.holm`.
- Once anyone has used a method, a change of rules means a new version number.
- Times of evoked responses are labelled "by software markers", because screen and sound latency has not been measured.
- Optional `stats` and `figures` are described in the shared rules.

## 4. Test it

Test what the method should find **and** what it must not find:

1. Synthetic data with a known effect gives the expected value.
2. Synthetic data without the effect gives no positive verdict.
3. Too little data gives a clear message.
4. Blinks or muscle noise in one condition do not turn into a finding.

```powershell
.venv\Scripts\python -m pytest tests\test_catalog_complete.py    # every card is complete
.venv\Scripts\python scripts\gen_experiments_docs.py             # refresh docs/EXPERIMENTS.md
```

Then run it once with the simulator. This checks the program, not the brain: the simulator is not evidence for an effect.

## Checklist

- [ ] The source is real, and its DOI or PMID opens the right article.
- [ ] Limits name the main confounds.
- [ ] Thresholds were fixed before any recording.
- [ ] Tests cover an effect, no effect and too little data.
- [ ] English translations are added.
- [ ] `docs/EXPERIMENTS.md` is regenerated.
