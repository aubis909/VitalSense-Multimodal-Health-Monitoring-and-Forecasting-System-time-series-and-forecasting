# VitalSense

**Multimodal health monitoring and time-series forecasting**

VitalSense is an educational Python project that replays recorded ICU vital signs, visualizes changes over time, and demonstrates transparent risk flags and short-term forecasts. A Streamlit dashboard provides the main interface, with an optional FastAPI service for local replay queries.

> **Research demonstration only.** The flags, forecasts and comparison model are unvalidated and must not be used for clinical decisions.

## Features

- Replay individual ICU records using their original observation times.
- Explore heart rate, temperature, blood pressure and arterial oxygen saturation.
- Flag illustrative threshold violations and sudden changes, with reading ages and missing-data indicators.
- Forecast the next observation using a rolling mean and compare it with a last-value baseline.
- Compare rule outputs with a Random Forest trained to imitate those rules.
- Query historical snapshots through a local API.

## Quick start

Install Python 3.11 or later. From the project directory in PowerShell, run

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python download_data.py
python -m streamlit run app.py
```

The download script retrieves the public PhysioNet archive. If `data/set-a.zip` already exists, you can skip the download. Streamlit opens the dashboard in your browser.

Choose an ICU record and adjust the replay time. Enable **Play replay** to advance the simulated clock. Use **Trends & forecast** to inspect a signal and **Evaluation** to review forecast errors and model agreement.

## Dataset

VitalSense uses [PhysioNet / Computing in Cardiology Challenge 2012, version 1.0.0](https://physionet.org/content/challenge-2012/1.0.0/), **Set A**. It contains 4,000 de-identified adult ICU stays with observations from the first 48 hours. Measurements are irregularly timed and some signals are missing.

The selected signals include heart rate, temperature, invasive and non-invasive blood pressure, and arterial oxygen saturation (SaO₂). SaO₂ is an arterial blood measurement and differs from wearable pulse oximetry (SpO₂).

The [official archive](https://physionet.org/files/challenge-2012/1.0.0/set-a.zip) is downloaded to `data/set-a.zip` and excluded from Git. PhysioNet lists the Open Data Commons Attribution License 1.0. Please attribute the dataset when publishing work based on it.

## How it works

1. **Read and clean** — Parse the archive, retain elapsed observation times, apply broad data-quality bounds and average duplicate measurements at the same time.
2. **Replay** — Show only observations available by the selected time. Stale readings are marked and excluded from scoring.
3. **Analyze** — Apply illustrative bands and change thresholds. Out-of-band readings and sudden changes contribute to transparent flags. An overall status requires three fresh modalities.
4. **Forecast** — Estimate the next observation from the rolling mean of recent readings. Chronological backtesting compares mean absolute error with the last-value baseline.
5. **Compare** — An optional Random Forest imitates the rule labels using a record-separated train/test split. Agreement with rules does not measure clinical accuracy.

The report describes both a Random Forest and a later rule-based replacement. This implementation uses the rules for the primary display and the classifier for comparison.

## Local API

```powershell
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Open [API documentation](http://127.0.0.1:8000/docs) while the server is running.

| Endpoint | Purpose |
| --- | --- |
| `GET /patients` | List available record IDs |
| `GET /patients/{record_id}/snapshot?minute=360` | Retrieve readings and flags at a replay time |

## Project structure

```text
app.py                  Streamlit dashboard
api.py                  FastAPI replay endpoints
download_data.py        Official dataset download
train_comparison.py     Random Forest training and evaluation
tsfa/
  data.py               Archive parsing and data-quality bounds
  analysis.py           Rules, forecasts and backtesting
  model.py              Model features and rule labels
models/                 Trained comparison model and evaluation
tests/                  Unit tests
requirements.txt        Python dependencies
```

## Tests and model training

```powershell
python -m unittest discover -s tests -v
python train_comparison.py
```

The included model was trained with scikit-learn 1.7.2. Retrain after changing the rules or model dependencies. Evaluation results are saved in `models/evaluation.txt`. Load only model files you trust.

## Limitations

This project replays historical data. It has no live device integration or clinical validation. Thresholds are illustrative, observations can be sparse, and the next observation time is unknown. The model learns rules derived from its own inputs, so its agreement metrics cannot establish diagnostic performance.
