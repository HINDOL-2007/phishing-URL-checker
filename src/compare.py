import importlib
from pathlib import Path
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
import torch

from ml_cnn import CharPhishingCNN, UrlCharDataset


def load_rule_checker():
    """Load the existing rule-based checker from src/ without opening URLs."""
    # Import dynamically so both package and top-level script layouts work cleanly.
    rules_mod = importlib.import_module("rules")
    scoring_mod = importlib.import_module("scoring")
    return rules_mod, scoring_mod


def predict_with_rules(urls: pd.Series, rules_mod, scoring_mod) -> list[int]:
    """Run the 5 existing rules on each URL string and map output to 1 (phishing) / 0 (safe)."""
    preds: list[int] = []

    # Check common function names so we match your existing rule-based checker cleanly.
    eval_rules_fn = getattr(rules_mod, "evaluate_rules", None) or getattr(rules_mod, "run_rules", None)
    score_fn = getattr(scoring_mod, "score_url", None) or getattr(scoring_mod, "calculate_score", None)

    for raw_url in urls:
        url_str = str(raw_url)
        if callable(eval_rules_fn) and callable(score_fn):
            triggered = eval_rules_fn(url_str)
            result = score_fn(triggered)
        elif callable(score_fn):
            result = score_fn(url_str)
        else:
            raise AttributeError(
                "Could not find rule evaluation/scoring functions in src/rules.py and src/scoring.py. "
                "Check function names and update predict_with_rules()."
            )

        # Normalize either a numeric score (>= 3) or a string/bool label into binary 0/1.
        if isinstance(result, bool):
            preds.append(1 if result else 0)
        elif isinstance(result, (int, float)):
            preds.append(1 if result >= 3 else 0)
        elif isinstance(result, dict):
            verdict = str(result.get("verdict", result.get("label", ""))).strip().lower()
            if verdict in {"phishing", "suspicious", "1", "true"}:
                preds.append(1)
            else:
                score_val = result.get("score", 0)
                preds.append(1 if float(score_val) >= 3.0 else 0)
        else:
            verdict_str = str(result).strip().lower()
            preds.append(1 if verdict_str in {"phishing", "suspicious", "1", "true"} else 0)

    return preds


def predict_with_baseline(urls: pd.Series, model_path: Path) -> list[int]:
    """Load saved TF-IDF + LogisticRegression pipeline and predict binary labels on test URLs."""
    baseline_model = joblib.load(model_path)
    preds = baseline_model.predict(urls.astype(str))
    return [int(p) for p in preds]


def predict_with_cnn(urls: pd.Series, labels: pd.Series, checkpoint_path: Path, batch_size: int = 128) -> list[int]:
    """Load saved character CNN checkpoint and predict binary labels on test URLs."""
    device = torch.device("cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    vocab = ckpt["vocab"]
    max_len = int(ckpt.get("max_len", 200))

    model = CharPhishingCNN(vocab_size=len(vocab)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dataset = UrlCharDataset(urls, labels, vocab, max_len=max_len)
    loader = torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=False)

    preds: list[int] = []
    with torch.no_grad():
        for batch_x, _ in loader:
            probs = model(batch_x).squeeze(1)
            batch_preds = (probs >= 0.5).to(torch.int64).cpu().numpy().tolist()
            preds.extend(batch_preds)
    return preds


def compute_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float | int]:
    """Compute accuracy, precision, recall, false positives, and false negatives."""
    acc = accuracy_score(y_true, y_pred) * 100.0
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0) * 100.0
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0) * 100.0
    # confusion_matrix orders binary classes as [0, 1] -> TN, FP, FN, TP.
    _, fp, fn, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy_pct": acc,
        "precision_pct": prec,
        "recall_pct": rec,
        "false_positives": int(fp),
        "false_negatives": int(fn),
    }


def print_comparison_table(rows: list[tuple[str, dict[str, float | int]]]) -> None:
    """Print one aligned comparison table across all evaluated models."""
    header = (
        f"{'Model':<28} | {'Accuracy':>9} | {'Precision':>9} | "
        f"{'Recall':>8} | {'False Pos':>9} | {'False Neg':>9}"
    )
    divider = "-" * len(header)
    print("\n=== Test Set Comparison (data/test.csv) ===")
    print(header)
    print(divider)
    for model_name, m in rows:
        print(
            f"{model_name:<28} | "
            f"{m['accuracy_pct']:>8.2f}% | "
            f"{m['precision_pct']:>8.2f}% | "
            f"{m['recall_pct']:>7.2f}% | "
            f"{m['false_positives']:>9d} | "
            f"{m['false_negatives']:>9d}"
        )
    print(divider)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    test_path = project_root / "data" / "test.csv"
    baseline_path = project_root / "models" / "baseline_logreg.joblib"
    cnn_path = project_root / "models" / "cnn_char.pt"

    # Evaluate all three approaches on the exact same held-out test.csv rows.
    df_test = pd.read_csv(test_path, usecols=["url", "label"], dtype={"url": "string"})
    df_test = df_test.dropna(subset=["url", "label"]).copy()
    urls = df_test["url"].astype(str)
    y_true = df_test["label"].astype(int).tolist()

    rules_mod, scoring_mod = load_rule_checker()
    rule_preds = predict_with_rules(urls, rules_mod, scoring_mod)
    base_preds = predict_with_baseline(urls, baseline_path)
    cnn_preds = predict_with_cnn(urls, df_test["label"].astype(int), cnn_path)

    comparison_rows = [
        ("5-Rule Checker", compute_metrics(y_true, rule_preds)),
        ("TF-IDF + LogReg Baseline", compute_metrics(y_true, base_preds)),
        ("Character CNN (PyTorch)", compute_metrics(y_true, cnn_preds)),
    ]
    print_comparison_table(comparison_rows)


if __name__ == "__main__":
    main()