# Phishing URL Checker

A Python 3 project that inspects URLs strictly as plain text, combining a five-rule heuristic checker, a TF-IDF + Logistic Regression baseline, a PyTorch character-level 1D CNN, a cloud-hosted Flask prediction API on Render, and a Chrome/Brave Manifest V3 extension, without opening or visiting any URLs.

## Table of Contents

1. [Safety Policy](#safety-policy-never-open-or-visit-urls)
2. [Problem Statement](#problem-statement)
3. [Proposed Solution](#proposed-solution)
4. [Dataset Information](#dataset-information)
5. [AI/ML Approach](#aiml-approach)
6. [Technical Implementation](#technical-implementation)
7. [Results & Evaluation](#results--evaluation)
8. [Practical Application](#practical-application)
9. [Future Scope](#future-scope)
10. [Acknowledgements](#acknowledgements)

## Safety Policy: Never Open or Visit URLs

This program **never** opens, requests, resolves, or visits any URL in `data/urls.csv` or from the active browser tab. It treats every URL strictly as a text string, and the browser extension only sends the active tab's URL string to the prediction API (`https://phishing-url-checker-xqpe.onrender.com/predict` or local `http://127.0.0.1:5000/predict`) without fetching page content. Never open or click unknown URLs from the dataset manually unless you are inside a safe, isolated environment.

## Problem Statement

Phishing is a trick in which an attacker sends a link that imitates a trusted place (a bank, a college portal, a delivery company) so that the victim types a password, card number or OTP on a fake page. The link itself (the URL) is the first thing a user sees, yet most people cannot judge it quickly: attackers hide the real host behind trusted-looking names, use raw IP addresses, stack subdomains, or bury the destination inside long paths.

The problem this project addresses:

> Given only the text of a URL, can a program decide whether it looks like phishing or safe, without ever visiting it?

This is a useful first-pass check because it is fast, needs no internet access to the suspicious site, and carries no risk of loading a malicious page. It is also a good first-year project in the domain of **AI + Automation + Cyber Security**: it uses automation (scanning thousands of URLs and writing a report), cyber security knowledge (how phishing URLs are built), and AI (a trained neural network).

## Proposed Solution

We built the checker in three stages, so each stage can be compared with the one before it:

| Version | Method | Purpose |
|---|---|---|
| Version 1 | Five hand-written rules, with a score threshold | Transparent baseline that anyone can read and explain |
| Version 2 | TF-IDF character n-grams + Logistic Regression | Fast, strong machine-learning baseline |
| Version 3 | PyTorch character-level 1D CNN | Neural-network model that learns URL patterns by itself |

All three models are evaluated on the **same held-out test set** (`data/test.csv`), so the comparison is fair. The character-level CNN model is deployed on Render via Flask + Gunicorn (`https://phishing-url-checker-xqpe.onrender.com`) and used by a Chrome/Brave extension that shows, for the page currently open in the browser, whether its URL looks like phishing or safe, together with a probability.

The project treats the result as a decision aid, not as proof: every prediction is a signal about the *shape* of a URL, not a guarantee about the page behind it.

## Dataset Information

| Item | Details |
|---|---|
| File | `data/urls.csv` (columns: `url`, `label`) |
| Original source file | A labelled CSV supplied by the team's data provider, with `1` = phishing and `0` = safe |
| Size | 95,913 rows in the original file; 2 duplicates removed, leaving 95,911 unique URLs |
| Class balance | About 48,000 safe and about 47,900 phishing URLs (nearly 50/50) |
| Format | Mostly scheme-less URLs (almost none start with `http://` or `https://`) |

### Label correction (important)

Our first version of `urls.csv` converted the original `0/1` labels to words the wrong way round, so "safe" and "phishing" were swapped on every row. The symptom was an accuracy of only 45.54% for the rule-based checker, with **0 of 48,009 "phishing" rows flagged**. Inspecting sample rows showed that the rows labelled "safe" were obvious fake-login pages, while the rows labelled "phishing" were ordinary sites. We rebuilt `urls.csv` directly from the original file with `1 → phishing` and `0 → safe`, after which the same rules gave 54.46%. All results in this README use the corrected file.

### Train / validation / test split

`src/ml_data.py` cleans the data (strips spaces, drops blank rows, removes duplicates, lowercases, and normalises URLs the same way at training and prediction time) and then makes a **stratified 80% / 10% / 10% split** with a fixed random seed:

| File | Share | Used for |
|---|---|---|
| `data/train.csv` | 80% | Fitting the models |
| `data/val.csv` | 10% | Choosing settings and watching for overfitting |
| `data/test.csv` | 10% | Final scores, used once at the end |

### Limitations of the dataset

- The safe and phishing URLs come from **different sources**, so a model can learn the *style* of each source (for example path words or URL length) rather than true phishing behaviour.
- The URLs are in an older style. Modern safe sites with long tracking parameters, or short and clean modern phishing URLs, may be misjudged.
- A high score on this dataset therefore means "accurate on this dataset", not "accurate on all URLs on the internet".

## AI/ML Approach

### Version 1: Five-rule checker

Each triggered rule adds one point, and a URL with a score of 3 or more is labelled `suspicious`. Rules and thresholds are named constants in `src/rules.py` and `src/scoring.py`, so they are easy to read and change. The thresholds (such as 75 characters) are our own choices, not scientific values.

### Version 2: TF-IDF character n-grams + Logistic Regression

The URL is cut into overlapping chunks of 2 to 4 characters. TF-IDF gives each chunk a weight based on how informative it is, and Logistic Regression learns which chunks point towards phishing. It trains in seconds and is a strong baseline for text-like data.

### Version 3: Character-level 1D CNN (PyTorch)

A Convolutional Neural Network (CNN) is a neural network that slides small filters over its input to detect local patterns. Here the input is the URL as a sequence of characters:

1. Each character is converted to an integer id, and URLs are padded or cut to a fixed maximum length.
2. An **embedding layer** turns each id into a small vector.
3. **1D convolution filters** slide along the URL and learn short character patterns (such as login-like words or odd symbol combinations).
4. **Global max pooling** keeps the strongest signal from each filter.
5. A **dense layer** and a **sigmoid** output produce the probability that the URL is phishing.

Working at character level means the model needs no hand-built word list and can still react to domains it has never seen.

A CNN is a neural network, not a large language model (LLM).

### Why this order of models

The rules show what a simple, explainable method can do. The TF-IDF model shows what a standard machine-learning method can do. The CNN is the neural-network model requested for the project. Reporting all three shows the improvement at each step and keeps the comparison honest.

### Metrics used

| Metric | Meaning |
|---|---|
| Accuracy | Correct predictions divided by all predictions |
| Precision | Of the URLs flagged as phishing, how many really were |
| Recall | Of the real phishing URLs, how many were caught |
| False positive | A safe URL wrongly flagged as phishing |
| False negative | A phishing URL missed and labelled safe |

Accuracy alone can hide which kind of mistake is happening, so precision, recall and both error counts are reported too.

## Technical Implementation

### What It Does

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
4. **CLI Prediction, Cloud/Local Flask API & Chrome Extension (`src/predict.py`, `src/server.py`, `extension/`):**
   - Supports single-URL CLI prediction (`src/predict.py`), serves `/health` and `/predict` on Render (`https://phishing-url-checker-xqpe.onrender.com`) or locally on `http://127.0.0.1:5000` (`src/server.py`), and checks the active browser tab URL via a Manifest V3 popup (`extension/`).

### Architecture

```text
Browser tab URL
      |
extension/popup.js  --- POST /predict (JSON: {"url": "..."}) --->  src/server.py (Flask + Gunicorn on Render)
                                                                          |
                                                                  src/predict.py
                                                          (same cleaning as training)
                                                                          |
                                                                   CNN model (PyTorch)
                                                                          |
      <---------- JSON: {"label": "...", "probability": ...} -------------+
```

The prediction code must clean a URL exactly the way the training data was cleaned; otherwise the model sees input that looks different from what it learned on and accuracy drops.

### Project Structure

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
├── tests/
│   └── test_rules.py
└── requirements.txt
```

### Live Cloud API

The trained CNN backend is hosted on Render (free tier):

- **Health check:** `https://phishing-url-checker-xqpe.onrender.com/health` (returns `{"model_loaded": true, "status": "ok"}`)
- **Prediction endpoint:** `POST https://phishing-url-checker-xqpe.onrender.com/predict` with JSON body `{"url": "https://example.com"}`

> **Note:** Render's free tier sleeps after ~15 minutes of inactivity, so the first request after a pause may take 30–50 seconds while the container wakes up.

### Local Setup (Optional)

Requirements: Python 3.12 in a virtual environment, with these libraries: `scikit-learn`, `pandas`, `numpy`, `joblib`, `flask`, `gunicorn` and `torch` (CPU build).

```powershell
py -3.12 -m venv C:\venvs\phishing-env
C:\venvs\phishing-env\Scripts\Activate.ps1
python -m pip install scikit-learn pandas numpy joblib flask gunicorn
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

If PowerShell blocks the activation script, run `Set-ExecutionPolicy -Scope Process Bypass` first. Run every command below from the project root (the folder that contains `data/` and `src/`), with `(phishing-env)` showing in the terminal.

### How to Run Locally

| Step | Command | What it does |
|---|---|---|
| 1 | `python src/main.py` | Runs the rule-based checker and writes `reports/report.csv` |
| 2 | `python src/ml_data.py` | Cleans the data and writes the train, validation and test files |
| 3 | `python src/ml_baseline.py` | Trains the TF-IDF + Logistic Regression baseline |
| 4 | `python src/ml_cnn.py` | Trains the character-level CNN |
| 5 | `python src/compare.py` | Compares the rules, the baseline and the CNN on the same test set |
| 6 | `python src/cnn_errors.py` | Shows examples the CNN got wrong |
| 7 | `python src/predict.py` | Predicts a single URL from the command line |
| 8 | `python tests/test_rules.py` | Runs the hand-made rule tests |
| 9 | `python src/server.py` | Starts the API locally at `http://0.0.0.0:5000` (reads `PORT` env var) |

### Installing & Using the Browser Extension

Anyone can install the extension without Python or a terminal:

1. Download `phishing-url-checker-extension.zip` from the **Releases** page on GitHub (or use the `extension/` folder from this repo) and extract it.
2. Open `chrome://extensions` (or `brave://extensions` / `edge://extensions`) and switch on **Developer mode**.
3. Click **Load unpacked** and choose the extracted folder containing `manifest.json`.
4. Pin **Phishing URL Checker (Char CNN)** to the toolbar, open any `https://` website, click the extension icon, and press **Check**.
5. If the first check times out while the Render free instance wakes up, wait ~30–50 seconds and click **Check** again.

## Results & Evaluation

### Evaluation protocol

- The data was split once (80% train, 10% validation, 10% test) with a fixed random seed.
- Validation data was used to choose settings; the test set was used once, at the end.
- The rules, the baseline and the CNN are all scored on the same `data/test.csv`.

### Results on the test set

Produced by running `python src/compare.py` on `data/test.csv` (9,590 URLs).

| Model | Accuracy | Precision | Recall | False positives | False negatives |
|---|---|---|---|---|---|
| Version 1: 5 rules (threshold 3) | 54.23% | 100.00% | 8.33% | 0 | 4,389 |
| Version 2: TF-IDF + Logistic Regression | 97.92% | 98.66% | 97.16% | 63 | 136 |
| Version 3: Character-level CNN | 96.94% | 97.63% | 96.22% | 112 | 181 |

### Rule-based result on the full corrected dataset

Run on all 95,911 unique URLs of the corrected `urls.csv` (not only the test split), the five rules gave:

| Result | Value |
|---|---|
| Accuracy | 54.46% (52,235 of 95,911) |
| Phishing URLs caught | 4,226 of 47,904 (about 9%) |
| Phishing URLs missed | 43,676 |
| Safe URLs wrongly flagged | 0 |

The rules never flagged a safe URL, but they missed about 91% of the phishing URLs. Most phishing URLs in this dataset trigger only one or two rules, so the threshold of 3 is too strict, and Rules 2 (`@`) and 3 (IP address) almost never fire here. Almost all of the rule-based signal comes from Rule 1 (length) and Rule 4 (keywords).

### Interpretation

- The machine-learning models learn many more patterns than five hand-written rules, and the results confirm it: accuracy rises from 54.23% (rules) to 97.92% (TF-IDF + Logistic Regression) and 96.94% (CNN).
- The rules have perfect precision (no false positives) but catch only 8.33% of phishing URLs, so they are safe to trust when they fire but miss most attacks.
- On this test set the simple TF-IDF + Logistic Regression baseline is slightly better than the CNN (fewer false positives and false negatives). The CNN is the deployed model because it works directly on characters and is the neural-network model required for the project, but the gap shows that a larger model is not automatically better on this dataset.
- Common CNN error patterns to inspect with `python src/cnn_errors.py` include long legitimate URLs with query strings/tracking parameters (false positives) and short, clean-looking phishing URLs (false negatives).
- A very high score on this dataset partly reflects the fact that the two classes come from different sources. It should not be read as the accuracy expected on every URL on the internet.

### Real-browser spot check

Because the dataset is old-style, results in a real browser may differ from the test-set numbers. The spot check below was run with the deployed CNN, passing every URL as text only (nothing was opened or visited):

| Group | Count | Correct | Notes |
|---|---|---|---|
| Sites normally used (safe) | 20 | 14 | Everyday `https://` homepages. Wrongly flagged as phishing: `github.com`, `linkedin.com`, `reddit.com`, `mail.google.com`, `sbi.co.in`, `claude.ai` |
| Dataset phishing URLs pasted as text (never opened) | 50 | 50 | Random sample of label-1 rows from `data/test.csv` (seed 42), tested without visiting. Optimistic, because these come from the same distribution the model trained on |
| Made-up suspicious URLs (fake domains) | 20 | 17 | Lookalike login URLs tested as text. Missed: `g00gle-security-alert.com`, `apple-id-locked.com`, `icloud-support-recover.site` |

### Known limitations

- The model sees only the text of the URL, not the page, the domain's age, or any blocklist.
- Lookalike spellings, shortened links and brand-new domains with clean-looking URLs can be missed (3 of 20 made-up lookalike URLs were missed in the spot check).
- Short, modern homepages of well-known sites can be wrongly flagged (6 of 20 everyday sites in the spot check), because the training data is old-style and contains few such URLs.
- `https` and a padlock do not prove a site is honest, and the model does not check them.
- The free Render instance sleeps when idle, which can add a 30–50 second cold-start delay on the first request.

## Practical Application

- **A first-pass URL screening tool.** A user can paste a suspicious link (as text) or check the page in the active tab and get a label and probability, without opening the link.
- **No-setup browser access.** Anyone can download the extension from GitHub Releases and check URLs against the hosted Render API without installing Python.
- **Batch automation.** `src/main.py` scans a whole CSV of URLs and writes a report, which is useful for reviewing a list of links collected from emails or messages.
- **Security awareness and teaching.** The five rules and the report show learners what makes a URL look suspicious, which supports phishing-awareness training.
- **A foundation for further work.** The same data pipeline, models and API can be extended with better data or additional signals.

This is an educational project, not a certified security product. It should never be the only thing anyone relies on to decide whether a link is safe.

## Future Scope

- Test on an independent dataset from different sources, to measure how well the models generalise beyond this dataset.
- Hybrid model: feed the five rule outputs into the model as extra features.
- More signals: domain age, blocklist lookups, lookalike-domain and internationalised-character detection, and link-shortener expansion done safely.
- Page-level analysis in an isolated environment (content, forms, certificates), strictly outside this project's current "never visit URLs" policy.
- Fully offline extension by converting the model to run inside the browser, so that no external server is needed.
- Explainability: show which parts of the URL pushed the decision, so that users learn from each prediction.
- Regular retraining on fresh data, with a feedback button so that users can report wrong predictions.
- Slimmer production dependencies by moving training-only imports (pandas, scikit-learn) out of inference modules so cloud deployments build faster and use less memory.

## Acknowledgements

- Our teacher, Mr. Sagar Suman, for the project topics, guidance and feedback.
- Our team members: Hindol Paramanick (team leader and developer), Vivek Shaw (data provider), Debannita Datta (report, presentation, documentation and testing support), Subrata Paul (report, presentation, documentation and testing support) ,Yash Seth (report, presentation, documentation and testing support) and Hritik Roshan Yadav (report, presentation, documentation and testing support) .
- The open-source projects used in this work: Python, scikit-learn, PyTorch, pandas, NumPy, joblib, Flask and Gunicorn.
- AI assistants, which were used as learning aids for explanations, code suggestions, debugging hints and review. All code was run and tested by the team.
