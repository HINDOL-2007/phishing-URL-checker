# Phishing URL Checker

A Python 3 project that inspects URLs strictly as plain text—combining a five-rule heuristic checker, a TF-IDF + Logistic Regression baseline, a PyTorch character-level 1D CNN, a local Flask prediction API, and a Chrome/Brave Manifest V3 extension—without opening or visiting any URLs.

## Safety Policy: Never Open or Visit URLs

This program **never** opens, requests, resolves, or visits any URL in `data/urls.csv` or from the active browser tab. It treats every URL strictly as a text string, and the browser extension only sends the active tab's URL string to the local Flask server (`http://127.0.0.1:5000/predict`) without fetching page content. Never open or click unknown URLs from the dataset manually unless you are inside a safe, isolated environment.

## What It Does

1. **Static Rule-Based Checker (`src/rules.py`, `src/scoring.py`, `src/main.py`):**
   - Reads `data/urls.csv` (expected columns: `url` and optional `label` with values `safe` or `phishing`), cleans whitespace, skips blank lines, and removes duplicates.
   - Evaluates each unique URL against five text/host rules (`1` point per rule triggered):
     - **Rule 1 (`excessive_length`):** URL length after stripping spaces is greater than `75` characters.
     - **Rule 2 (`at_symbol`):** URL contains `@`.
     - **Rule 3 (`ip_address_host`):** Hostname is a valid IPv4 or IPv6 address instead of a domain name.
     - **Rule 4 (`suspicious_keyword`):** URL contains any of `login`, `verify`, `secure`, `account`, or `update` (case-insensitive).
     - **Rule 5 (`too_many_dots_in_host`):** Hostname contains more than `4` dots.
   - Labels a URL `"suspicious"` if its score is `3` or higher, and `"safe"` otherwise, printing summary metrics and writing `reports/report.csv` (`url,score,rules_triggered,predicted_label,real_label`).
2. **ML Data Split, Baseline & Character-Level 1D CNN (`src/ml_data.py`, `src/ml_baseline.py`, `src/ml_cnn.py`):**
   - Cleans and deduplicates `data/urls.csv`, normalizes labels (`safe` = `0`, `phishing` = `1`), and splits into stratified `data/train.csv` (80%), `data/val.csv` (10%), and `data/test.csv` (10%).
   - Trains a TF-IDF character n-gram (2–4) + `LogisticRegression` baseline (`models/baseline_logreg.joblib`) and a PyTorch character-level 1D CNN (`models/cnn_char.pt`).
3. **Model Evaluation & Error Inspection (`src/compare.py`, `src/cnn_errors.py`):**
   - Compares the 5-rule checker, TF-IDF baseline, and character CNN on `data/test.csv` and prints false-positive and false-negative CNN examples.
4. **CLI Prediction, Local Flask API & Chrome Extension (`src/predict.py`, `src/server.py`, `extension/`):**
   - Supports single-URL CLI prediction (`src/predict.py`), serves `/health` and `/predict` locally on `http://127.0.0.1:5000` (`src/server.py`), and checks the active browser tab URL via a Manifest V3 popup (`extension/`).

## Project Structure

```text
phishing-url-checker/
├── data/
│   ├── test.csv
│   ├── train.csv
│   ├── urls.csv
│   └── val.csv
├── docs/
│   └── README.md
├── extension/
│   ├── manifest.json
│   ├── popup.html
│   └── popup.js
├── models/
│   ├── baseline_logreg.joblib
│   └── cnn_char.pt
├── reports/
│   └── report.csv
├── src/
│   ├── cnn_errors.py
│   ├── compare.py
│   ├── main.py
│   ├── ml_baseline.py
│   ├── ml_cnn.py
│   ├── ml_data.py
│   ├── predict.py
│   ├── rules.py
│   ├── scoring.py
│   └── server.py
└── tests/
    └── test_rules.py
