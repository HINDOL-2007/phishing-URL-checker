# Phishing URL Checker

A beginner-friendly Python 3 project that inspects URLs strictly as plain text using five static rules and the Python standard library (no `pip` installs required).

## Safety Policy: Never Open or Visit URLs

This program **never** opens, requests, resolves, or visits any URL in `data/urls.csv` or anywhere else. It does not import network modules (`urllib.request`, `http.client`, `socket`, etc.) and treats every URL purely as a text string. Never open or click unknown URLs from the dataset manually either unless you are inside a safe, isolated environment.

## What It Does

1. Reads `data/urls.csv` (expected columns: `url` and optional `label` with values `safe` or `phishing`).
2. Cleans whitespace, skips blank URL lines, and removes duplicate URLs.
3. Evaluates each unique URL against five text/host rules (`1` point per rule triggered):
   - **Rule 1 (`excessive_length`):** URL length after stripping spaces is greater than `75` characters.
   - **Rule 2 (`at_symbol`):** URL contains `@`.
   - **Rule 3 (`ip_address_host`):** Hostname is a valid IPv4 or IPv6 address instead of a domain name.
   - **Rule 4 (`suspicious_keyword`):** URL contains any of `login`, `verify`, `secure`, `account`, or `update` (case-insensitive).
   - **Rule 5 (`too_many_dots_in_host`):** Hostname contains more than `4` dots.
4. Labels a URL `"suspicious"` if its score is `3` or higher, and `"safe"` otherwise.
5. Prints input counts, a prediction summary, and (when real labels are present) accuracy, a 2x2 counts table, False Positive / False Negative counts, and up to 5 example URLs per error type.
6. Writes `reports/report.csv` with columns: `url,score,rules_triggered,predicted_label,real_label`.

## Project Structure

```text
phishing-url-checker/
├── data/
│   └── urls.csv
├── docs/
│   └── README.md
├── reports/
│   └── report.csv
├── src/
│   ├── main.py
│   ├── rules.py
│   └── scoring.py
└── tests/
    └── test_rules.py
