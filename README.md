# LogIQ — Intelligent System Failure Prediction & Log Anomaly Detection

**LogIQ** is a 100% local, offline-first Python & Machine Learning application that analyzes raw system/application logs, detects anomalous behavior using **Isolation Forest**, scores system risk from **0–100**, flags suspicious log entries with explainable reasons, persists alerts in **SQLite (WAL mode)**, and visualizes everything in an interactive **Streamlit + Plotly** dashboard — with **zero paid APIs**.

---

## Problem Statement

Production servers and distributed systems emit thousands to millions of log lines where early indicators of failures (memory leaks, disk I/O stalls, authentication brute-force bursts, and service crashes) are buried inside normal noise. Manual log inspection is slow and reactive. LogIQ automates log normalization, statistical time-window feature engineering, anomaly scoring, and alert triage on a standard CPU laptop.

---

## Key Features

- **Log Upload & Format Support:** Upload `.log` and `.txt` files with validation, or use bundled sample logs and the built-in synthetic scenario generator.
- **Parsing & Normalization:** Auto-detects LogIQ canonical pipe format, **Loghub BGL** format, and flexible generic/syslog lines; masks dynamic tokens (IPs, UUIDs, hex IDs, block IDs, paths, numbers) into reusable templates; handles blank and malformed lines gracefully.
- **Severity Categorization:** Standardizes arbitrary severity labels and keyword fallbacks into `INFO`, `WARNING`, `ERROR`, and `FATAL`.
- **Feature Engineering (Pandas & NumPy):** Fixed time-window aggregation computing log counts, level counts/ratios, weighted severity score, template diversity (Shannon entropy), critical keyword hits, inter-arrival timing stats, error deltas, and volume/error z-scores.
- **Isolation Forest Anomaly Detection:** Unsupervised anomaly detection with **optional `StandardScaler`**, configurable `contamination` and tree count, plus an automatic **heuristic fallback** when fewer than 5 time windows are available.
- **Risk Scoring & Classification:** Normalized **0–100** System Risk Score mapped to `Low` (`0–39`), `Medium` (`40–64`), `High` (`65–84`), and `Critical` (`85–100`).
- **Suspicious Log Identification:** Surfaces individual flagged log lines with clear human-readable reasons (anomalous window, severity, critical keyword, BGL alert tag, rare template).
- **Simulated Live Log Replay:** Non-blocking, controllable replay (`Start / Resume`, `Step +1 Batch`, `Pause / Reset`) for easy live demonstrations.
- **Interactive Plotly Dashboard:** Risk gauge, severity breakdown, anomaly timeline with threshold bands, stacked log-level chart, and top suspicious services bar chart.
- **SQLite Alert Persistence:** WAL-mode database (`analysis_runs` and `alerts`), parameterized SQL queries, automatic duplicate alert skipping, severity/status filtering, alert triage (`Open`, `Acknowledged`, `Resolved`), single deletion, and confirmed history cleanup.
- **CSV Report Export:** One-click CSV downloads for scored windows, suspicious logs, and persisted alerts.

---

## Architecture & Workflow

```text
Input Sources (.log/.txt Upload | Synthetic Generator | Bundled Samples | Replay)
        │
        ▼
src/logiq/parser.py       ──► Format detection, level mapping, regex normalization
        │
        ▼
src/logiq/features.py     ──► Pandas/NumPy time-window feature matrix (20 features)
        │
        ▼
src/logiq/detector.py     ──► Optional StandardScaler + Isolation Forest + 0–100 Risk Score
        │
        ├──► src/logiq/database.py ──► SQLite (WAL) runs & deduplicated alerts
        ├──► src/logiq/charts.py   ──► Plotly interactive figures
        └──► app.py                ──► 4-tab Streamlit Dashboard + CSV exports
```

---

## Technologies Used

- **Language:** Python 3.11+ (tested on Python 3.13.0)
- **Data & ML:** Pandas, NumPy, Scikit-learn (`IsolationForest`, `StandardScaler`)
- **Dashboard & Charts:** Streamlit, Plotly
- **Persistence:** SQLite (`sqlite3` built-in standard library, WAL mode)
- **Config & Utilities:** PyYAML, python-dateutil
- **Testing:** pytest

*Zero paid APIs, zero external databases, zero GPU requirements.*

---

## Installation

1. Clone the repository and open the `LogIQ` directory.
2. (Recommended) Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
3. Install dependencies:
   ```powershell
   pip install -r requirements-dev.txt
   ```

---

## Running the Application

Launch the Streamlit dashboard from the project root:

```powershell
streamlit run app.py
```

Regenerate bundled sample logs anytime (deterministic, fixed seed):

```powershell
$env:PYTHONPATH = "src"
python -m logiq.synthetic
```

Run the automated test suite:

```powershell
pytest -v
```

---

## Sample Datasets

LogIQ includes two deterministic sample files in `data/samples/` so it runs immediately without downloading large external archives:

| File | Format | Lines | Contents |
| :--- | :--- | ---: | :--- |
| `data/samples/synthetic_mixed.log` | Pipe (`TS \| LEVEL \| service \| message`) | 2,400 | 3-hour normal baseline with 4 injected failure episodes: memory leak, authentication burst, disk I/O failure, and service crash |
| `data/samples/bgl_sample.log` | Loghub Blue Gene/L (BGL) | 1,200 | Realistic BGL structure with normal nodes + 3 alert episodes (`KERNDTLB`, `APPREAD`, `KERNSTOR`) |

For real-world benchmark datasets (optional), see [Loghub](https://github.com/logpai/loghub) (BGL, OpenStack, HDFS, Linux).

---

## ML Algorithm Explanation

- **Isolation Forest** isolates rare observations by randomly choosing a feature and a split threshold across an ensemble of trees. Anomalous time windows require fewer splits (shorter average path length), producing lower `decision_function` scores.
- **Optional `StandardScaler`:** Enabled by default so users can toggle and compare scaled vs. unscaled behavior. Because Isolation Forest uses axis-aligned random splits, it is largely scale-invariant, making this a clean diagnostic knob.
- **Hybrid Risk Score (0–100):** Combines normalized Isolation Forest outlierness (`0.40`), anomaly flag bonus (`0.15`), weighted severity score (`0.25`), error/fatal rate (`0.12`), and critical-keyword ratio (`0.08`), strictly clipped to `[0, 100]`. This prevents healthy all-normal log files from producing false `Critical` alerts under naive min-max scaling.
- **Insufficient-Data Fallback:** When fewer than 5 time windows are present (e.g., tiny uploads or early replay ticks), LogIQ falls back cleanly to a deterministic severity heuristic instead of failing.

---

## 📸 Application Screenshots

### 1. Dashboard Overview
![LogIQ Dashboard](screenshots/dashboard.png)

### 2. Suspicious Log Detection
![Suspicious Logs](screenshots/suspicious-logs.png)

### 3. Live Replay Demo
![Live Replay](screenshots/live-replay.png)

### 4. Saved Alerts
![Saved Alerts](screenshots/saved-alerts.png)

---
## Limitations & Future Enhancements

**Current MVP Limitations:**
- Unsupervised scoring flags statistical deviations and error storms, not supervised failure-lead-time probabilities (`P(failure in next Δt)`).
- Fixed time-window aggregation does not model sequential order across individual log templates (unlike LSTM/DeepLog).
- Live monitoring uses simulated replay rather than a real-time OS log tailer.
- Designed for single-user local execution (SQLite).

**Planned Enhancements:**
- Optional supervised failure prediction (Random Forest / HistGradientBoosting) using labeled BGL/HDFS history.
- Sliding/overlapping windows and TF-IDF text features.
- Live log ingestion / webhook alerting and Docker packaging.

