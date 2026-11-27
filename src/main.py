import csv
from pathlib import Path

from scoring import score_url

# Constants at the top define paths, CSV columns, and example limits clearly.
DEFAULT_INPUT_PATH = Path("data/urls.csv")
DEFAULT_REPORT_PATH = Path("reports/report.csv")
REPORT_COLUMNS = [
    "url",
    "score",
    "rules_triggered",
    "predicted_label",
    "real_label",
]
MAX_ERROR_EXAMPLES = 5


def load_unique_urls(csv_path: Path) -> tuple[list[dict], dict]:
    """Read urls.csv, strip spaces, skip blank URLs, and deduplicate URLs."""
    stats = {
        "rows_read": 0,
        "rows_skipped": 0,
        "duplicates_removed": 0,
        "has_real_label": False,
    }
    unique_records = []
    seen_urls = set()

    with csv_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            return unique_records, stats

        normalized_fields = [name.strip().lower() for name in reader.fieldnames]
        if "url" not in normalized_fields:
            raise ValueError("CSV file is missing the required 'url' column.")

        has_label_col = "label" in normalized_fields
        stats["has_real_label"] = has_label_col

        for raw_row in reader:
            stats["rows_read"] += 1

            row = {
                (key.strip().lower() if key is not None else ""): value
                for key, value in raw_row.items()
            }

            raw_url = row.get("url") or ""
            cleaned_url = raw_url.strip()

            if not cleaned_url:
                stats["rows_skipped"] += 1
                continue

            if cleaned_url in seen_urls:
                stats["duplicates_removed"] += 1
                continue

            seen_urls.add(cleaned_url)

            real_label = None
            if has_label_col:
                raw_label = row.get("label")
                if raw_label is not None and raw_label.strip() != "":
                    real_label = raw_label.strip().lower()

            unique_records.append(
                {
                    "url": cleaned_url,
                    "real_label": real_label,
                }
            )

    return unique_records, stats


def summarize_predictions(scored_items: list[dict]) -> dict:
    """Count how many unique URLs were predicted as safe or suspicious."""
    summary = {
        "safe": 0,
        "suspicious": 0,
    }
    for item in scored_items:
        predicted = item["predicted_label"]
        if predicted in summary:
            summary[predicted] += 1
    return summary


def write_report_csv(scored_items: list[dict], report_path: Path) -> None:
    """Write scored URL rows to reports/report.csv, creating parent dir if needed."""
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=REPORT_COLUMNS)
        writer.writeheader()

        for item in scored_items:
            rules_text = "|".join(item["rules_triggered"])
            real_label_text = item["real_label"] if item["real_label"] is not None else ""

            writer.writerow(
                {
                    "url": item["url"],
                    "score": item["score"],
                    "rules_triggered": rules_text,
                    "predicted_label": item["predicted_label"],
                    "real_label": real_label_text,
                }
            )


def evaluate_predictions(scored_items: list[dict]) -> dict | None:
    """Compare predicted labels against real labels when available.

    Here "positive" means predicted as "suspicious" (flagged) and "negative"
    means predicted as "safe".
    - True Positive (TP): real == "phishing" and predicted == "suspicious"
    - False Positive (FP): real == "safe" and predicted == "suspicious"
    - False Negative (FN): real == "phishing" and predicted == "safe"
    - True Negative (TN): real == "safe" and predicted == "safe"
    """
    labeled_items = [
        item for item in scored_items if item["real_label"] in ("safe", "phishing")
    ]
    if not labeled_items:
        return None

    tp = 0
    fp = 0
    fn = 0
    tn = 0
    false_positives = []
    false_negatives = []

    for item in labeled_items:
        real = item["real_label"]
        pred = item["predicted_label"]

        if real == "phishing" and pred == "suspicious":
            tp += 1
        elif real == "safe" and pred == "suspicious":
            fp += 1
            if len(false_positives) < MAX_ERROR_EXAMPLES:
                false_positives.append(item["url"])
        elif real == "phishing" and pred == "safe":
            fn += 1
            if len(false_negatives) < MAX_ERROR_EXAMPLES:
                false_negatives.append(item["url"])
        elif real == "safe" and pred == "safe":
            tn += 1

    total = tp + fp + fn + tn
    correct = tp + tn
    accuracy = (correct / total) * 100 if total > 0 else 0.0

    return {
        "evaluated_count": total,
        "correct_count": correct,
        "accuracy_pct": accuracy,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def print_accuracy_report(metrics: dict) -> None:
    """Print accuracy, 2x2 counts table, and up to 5 examples per error type."""
    print("\n--- Accuracy Evaluation ---")
    print(
        f"Accuracy: {metrics['accuracy_pct']:.2f}% "
        f"({metrics['correct_count']}/{metrics['evaluated_count']})"
    )
    print(f"False Positives (safe URLs flagged as suspicious): {metrics['fp']}")
    print(f"False Negatives (phishing URLs missed as safe): {metrics['fn']}")

    # 2x2 table comparing real label (rows) against predicted label (columns).
    print("\n2x2 Counts Table:")
    print(f"{'Real \\ Predicted':<18} {'suspicious':<12} {'safe':<12}")
    print(f"{'phishing':<18} {metrics['tp']:<12} {metrics['fn']:<12}")
    print(f"{'safe':<18} {metrics['fp']:<12} {metrics['tn']:<12}")

    print(f"\nFalse Positive examples (up to {MAX_ERROR_EXAMPLES}):")
    if metrics["false_positives"]:
        for url in metrics["false_positives"]:
            print(f"  - {url}")
    else:
        print("  (none)")

    print(f"\nFalse Negative examples (up to {MAX_ERROR_EXAMPLES}):")
    if metrics["false_negatives"]:
        for url in metrics["false_negatives"]:
            print(f"  - {url}")
    else:
        print("  (none)")


def main() -> int:
    """Run CSV loading, scoring, summary, CSV export, and optional evaluation."""
    if not DEFAULT_INPUT_PATH.exists():
        print(
            f"Error: Input file not found at '{DEFAULT_INPUT_PATH}'. "
            "Please place urls.csv inside the data/ folder and try again."
        )
        return 1

    try:
        records, stats = load_unique_urls(DEFAULT_INPUT_PATH)
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1
    except OSError as exc:
        print(f"Error reading '{DEFAULT_INPUT_PATH}': {exc}")
        return 1

    scored_items = []
    for record in records:
        result = score_url(record["url"])
        scored_items.append(
            {
                "url": record["url"],
                "score": result["score"],
                "rules_triggered": result["rules_triggered"],
                "predicted_label": result["label"],
                "real_label": record["real_label"],
            }
        )

    summary = summarize_predictions(scored_items)
    write_report_csv(scored_items, DEFAULT_REPORT_PATH)

    print(f"Rows read: {stats['rows_read']}")
    print(f"Rows skipped: {stats['rows_skipped']}")
    print(f"Duplicates removed: {stats['duplicates_removed']}")
    print(f"Unique URLs processed: {len(scored_items)}")
    print(f"Predicted safe: {summary['safe']}")
    print(f"Predicted suspicious: {summary['suspicious']}")
    print(f"Report saved to: {DEFAULT_REPORT_PATH}")

    metrics = evaluate_predictions(scored_items)
    if metrics is not None:
        print_accuracy_report(metrics)
    else:
        print("\nNo real labels found; skipping accuracy evaluation.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())