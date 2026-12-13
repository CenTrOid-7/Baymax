# Baymax

An ECG analysis / triage system built on the [PTB-XL](https://physionet.org/content/ptb-xl/)
12-lead electrocardiogram dataset. The goal is to turn a raw 10-second ECG into
calibrated probabilities for the five diagnostic superclasses used in the PTB-XL
benchmark, and then into a triage recommendation and robot behaviour.

## Architecture (six layers)

| Layer | Package | State |
|---|---|---|
| 1. Data | `modules/ecg/data.py`, `modules/ecg/preprocess.py` | PTB-XL loader + derived arrays |
| 2. Perception | `modules/ecg/`, `modules/skin/` | ECG baseline + deep model code; skin model code (needs data) |
| 3. Triage (core) | `triage/` | deterministic NEWS2 engine + LLM boundary |
| 4. Interaction | `triage/llm.py`, `triage/retrieval.py` | narration, intake JSON, local BM25 RAG |
| 5. Robot interface | `interfaces/` | Pydantic messages + mock hardware |
| 6. Evaluation | `evaluation/` | metrics, reports, frozen protocol |

**Safety rule:** only the deterministic rule engine sets urgency. The LLM writes
intake questions, explanations and guideline answers; it cannot raise or lower
urgency. See `triage/engine.py`, `triage/llm.py`, and the adversarial tests in
`tests/test_triage.py`.

## Dataset

`data/raw/ptbxl/` contains PTB-XL v1.0.3 (low-resolution 100 Hz records in
`records100/`, plus `ptbxl_database.csv` and `scp_statements.csv`).

* 21,799 recordings (21,388 have at least one diagnostic superclass), 12 leads,
  10 s, 100 Hz.
* Labels: `NORM`, `MI`, `STTC`, `CD`, `HYP` (multi-label).
* Folds are patient-wise (`strat_fold`): 1-8 train, 9 validation, 10 test.

## Current pipeline

```
raw WFDB  ->  preprocess.py  ->  X_100hz.npy / Y.npy / meta.csv
                                        |
                                        v
                              features.py  ->  features_100hz.npy
                                        |
                                        v
                              baseline.py  ->  joblib model + JSON reports
                                         |
                                         +-> deep.py -> 1D ResNet + calibration

skin:  HAM10000 metadata -> lesion-wise split -> SkinCNN / timm -> JSON report
```

### 1. Data + preprocessing — `modules/ecg/data.py`, `modules/ecg/preprocess.py`

* `data.py` is the canonical loader: SCP codes -> diagnostic superclasses,
  patient-wise splits, label vectors, lazy waveform access. Every other module
  goes through it so the split lives in one place.
* `preprocess.py` loads the labelled records through the loader, band-pass
  filters 0.5-40 Hz (`sosfiltfilt`), and z-scores each lead using **train-fold
  statistics only** (no leakage). It also verifies patient-wise fold disjointness.
* Writes `data/derived/ptbxl/X_100hz.npy` (float32, `21388 x 1000 x 12`),
  `Y.npy`, `meta.csv`, `norm_stats.json`.

### 2. Feature extraction — `modules/ecg/features.py`

366 hand-crafted features, vectorised and chunked (full dataset ~60 s on CPU):

* per lead (30 x 12): distribution stats, Hjorth parameters, autocorrelation,
  FFT band powers (0.5-4 / 4-8 / 8-15 / 15-30 / 30-45 Hz), spectral centroid,
  spread, entropy, dominant frequency;
* rhythm (6): heart rate, RR median/std/CV/RMSSD and R-peak count from lead II.

### 3. Baseline — `modules/ecg/baseline.py`

One-vs-rest classifier per superclass, thresholds tuned on the validation split
(max F1) and frozen before touching test. Two interchangeable backends:

```bash
.venv\Scripts\python.exe -m modules.ecg.baseline --model hgb      # default
.venv\Scripts\python.exe -m modules.ecg.baseline --model logreg
.venv\Scripts\python.exe -m modules.ecg.baseline --recompute      # re-extract features
```

Held-out test split (fold 10, n = 2158):

| class | AUC | precision | recall | F1 | specificity | support |
|-------|-----|-----------|--------|----|-------------|---------|
| NORM  | 0.923 | 0.804 | 0.863 | 0.833 | 0.831 | 963 |
| MI    | 0.870 | 0.598 | 0.736 | 0.660 | 0.831 | 550 |
| STTC  | 0.915 | 0.684 | 0.774 | 0.726 | 0.886 | 521 |
| CD    | 0.887 | 0.739 | 0.661 | 0.698 | 0.930 | 496 |
| HYP   | 0.901 | 0.574 | 0.653 | 0.611 | 0.933 | 262 |

* **Macro AUC 0.899**, macro F1 0.706, micro F1 0.733, exact-match 0.526.
* Abnormal-vs-normal: precision 0.883, recall 0.831, F1 0.856.
* Logistic-regression baseline: macro AUC 0.888, macro F1 0.690 (shows the
  features carry signal; boosting adds the rest).

Reports live in `evaluation/reports/`, fitted models in
`data/derived/ptbxl/baseline_*.joblib`.

### 4. Metrics — `evaluation/metrics.py`

Multi-label-aware evaluation shared by every model: per-class/macro AUC,
validation threshold tuning, precision/recall/F1/specificity, micro/exact-match,
and an abnormal-vs-normal summary. `format_report` renders markdown tables.

### 5. Deep ECG model — `modules/ecg/model.py`, `dataset.py`, `deep.py`

A compact 1D ResNet (~1.3 M parameters) over the 12-lead signal, with
training-only augmentation (time shift, amplitude jitter, noise, lead dropout),
per-class positive weighting, early stopping on **validation macro AUC**, and a
frozen test evaluation.

```bash
.venv\Scripts\python.exe -m modules.ecg.deep --smoke --threads 4   # pipeline check
.venv\Scripts\python.exe -m modules.ecg.deep --epochs 30 --threads 4
.venv\Scripts\python.exe -m modules.ecg.deep --epochs 60 --device cuda  # GPU/Colab
```

It fits temperature scaling on validation logits, freezes validation-tuned
thresholds, and writes per-seed reports plus
`data/derived/ptbxl/ecg_resnet1d.pt`. A 2-epoch smoke run on 1,200 records
reached test macro AUC 0.854 — useful only as a pipeline check, not a result.

### 6. Calibration — `evaluation/calibration.py`

Temperature scaling fitted on validation logits only, plus ECE, reliability
curves and Brier score per class. ICU-style deployment needs to know whether
"0.8" means 80 %, not just how well the model ranks records.

### 7. Skin / image recognition — `modules/skin/`

* `data.py` — HAM10000 loader with **lesion-wise** splits (near-duplicate images
  of one lesion never cross train/test).
* `model.py` — compact 4-stage CNN (~1.5 M parameters), with an optional
  `timm` EfficientNet-B0 backbone for the stronger candidate.
* `train.py` — weighted cross-entropy, early stopping on validation macro AUC,
  validation-tuned thresholds, JSON report and checkpoint.

```bash
.venv\Scripts\python.exe -m modules.skin.train --synthetic  # pipeline check only
.venv\Scripts\python.exe -m modules.skin.train --epochs 25
.venv\Scripts\python.exe -m modules.skin.train --backbone timm
```

**No skin model has been trained yet** — HAM10000 is not on disk. The code is
ready; downloading the dataset is the next step. Output is always a
"needs clinician review" label with confidence, never a diagnosis.

### 8. Triage — `triage/`

* `news2.py` — NEWS2 scoring transcribed from the RCP 2017 chart (Charts 1, 2
  and 4), including SpO2 Scale 2 (locked behind clinician-confirmed hypercapnic
  respiratory failure) and the +2 supplemental-oxygen weighting. Pure functions,
  no model.
* `engine.py` — maps NEWS2 risk to `routine / urgent / emergency`, scores partial
  vitals without imputing, and lets only a `critical` perception finding escalate
  to `urgent` (never to `emergency`).
* `llm.py` — local Ollama client + the safety boundary. `Narration.urgency` is
  copied from the finished decision, never parsed from model text; an adversarial
  "this is not urgent" reply is replaced with a deterministic fallback. Guideline
  answers refuse without retrieved passages and attach citations from the
  passages, not from the model.

### 9. Local retrieval + demo — `triage/retrieval.py`, `scripts/`

A dependency-free BM25 retriever over a citable JSONL corpus. It keeps
`source`/`section`/`url` on every chunk, drops weak matches so the narrator
refuses instead of guessing, and attaches citations from passage metadata.

```bash
python -m scripts.build_guideline_corpus --input data/guidelines/raw \
    --output data/guidelines/corpus.jsonl
python -m scripts.demo_triage --mock --rr 25 --spo2 90 --bp 90 --pulse 131 --temp 39.5
```

### 10. Robot interface — `interfaces/`

* `messages.py` — immutable Pydantic contract with discriminated unions:
  `Heartbeat`, `RobotState`, `PressureReading`, `ImuReading`, `JointState`,
  `Ack`, `ErrorEvent`, and commands `SetPressure`, `MoveJoint`, `Speak`,
  `Dispense`, `Stop`, `Reset`. Separate air chambers per limb are modelled
  explicitly (`limb`, `chamber`).
* `mock.py` — deterministic hardware simulator with independent chamber
  pressure ramps, joint velocity limits, a latching e-stop, and dispensing off by
  default.

### 11. Frozen evaluation protocol

`evaluation/PROTOCOL.md` + `evaluation/protocol.json` fix the splits, metrics,
threshold policy, statistical tests and the triage/LLM experiment before any
deep-model or LLM result is seen. The existing baseline is treated as a pilot
and will be re-run under the protocol.

## Tests

```bash
.venv\Scripts\python.exe -m unittest discover -s tests -v
```

139 tests currently pass. They cover the data loader (folds, labels, signal
load), preprocessing (filter attenuation, train-only normalisation), feature
extraction, metric maths, temperature scaling/ECE/Brier, the 1D ResNet and
augmentation, lesion-wise skin splits and image tensors, NEWS2 boundaries and
aggregate/red-score behaviour, the LLM boundary (adversarial reply cannot lower
urgency), BM25 retrieval and citation provenance, and the robot message
contract + mock dynamics.

## Project layout

```
modules/ecg/      PTB-XL loader, preprocess, features, baseline,      [implemented]
                  1D ResNet, augmentation, training script
modules/skin/     HAM10000 loader, lesion splits, CNN/timm, training   [code only]
triage/           NEWS2 engine, schemas, LLM boundary, BM25 retrieval [implemented]
interfaces/       Pydantic robot messages + mock hardware             [implemented]
evaluation/       metrics, calibration, frozen protocol, reports      [implemented]
scripts/          guideline corpus builder, software-only demo        [implemented]
docs/             data sources, local LLM, Raspberry Pi               [implemented]
tests/            139 unit tests                                      [implemented]
data/             raw PTB-XL and derived arrays                       (git-ignored)
```

## Documentation

* `docs/DATA_SOURCES.md` — where to get data for every perception module, with
  access/licence notes and a download order.
* `docs/RASPBERRY_PI.md` — hardware, ONNX/TFLite/GGUF export and quantisation,
  latency budgets, real-time process layout, power and safety for the Pi.
* `docs/LOCAL_LLM.md` — choosing and running a local GGUF/Ollama model, and
  verifying that it cannot change urgency.
* `docs/MODELS_STATUS.md` — exactly which models have code, weights and trained
  results, and what is still pending.
* `evaluation/PROTOCOL.md` — the frozen evaluation protocol.

## Next steps

1. **Finish the deep ECG run**: the CPU pilot is running; the protocol calls for
   5 seeds on a GPU/Colab, then the comparison with the 0.899 macro-AUC baseline.
2. **Download HAM10000** and train the skin model (CNN baseline first, then
   EfficientNet-B0 via timm); report lesion-wise held-out macro AUC.
3. **Other perception modules**: BIDMC PPG baseline, CirCor heart sounds,
   ICBHI lung sounds, MediaPipe face/pose.
4. **Guideline corpus**: place official WHO/IFRC/NICE documents in
   `data/guidelines/raw/`, build the JSONL, and evaluate RAG answers with
   clinician-reviewed questions.
5. **LLM weights**: pull a local 3B GGUF via Ollama and benchmark narration
   latency; no cloud API for MIMIC-derived text.
6. **Interaction**: Whisper (English-only or multilingual) + Piper, after the
   language decision; structured intake via `Narrator.intake_plan`.

## Environment

The project uses a `uv`-managed virtualenv (`.venv`, Python 3.12). `requirements.txt`
was a UTF-16 `pip freeze` (unreadable by pip) and has been re-encoded as UTF-8;
`pydantic` is now a runtime dependency for the triage and interface layers.

PyTorch 2.15.0+cpu is installed in the venv. For a GPU machine, reinstall with
the appropriate CUDA wheel rather than using the `+cpu` build:

```bash
uv pip install torch --torch-backend cuda
```
