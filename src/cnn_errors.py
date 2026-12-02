from pathlib import Path
import pandas as pd
import torch

from ml_cnn import CharPhishingCNN, UrlCharDataset


def diagnose_url(url: str, true_label: int, pred_label: int, prob: float) -> str:
    """Explain plausible text-pattern reasons why a character CNN might misclassify a URL."""
    reasons: list[str] = []
    error_type = "False Positive (predicted phishing, actually safe)" if pred_label == 1 else "False Negative (predicted safe, actually phishing)"

    # Look at surface string cues the CNN sees directly in the cleaned text.
    lower_url = url.lower()
    host_part = lower_url.split("/", 1)[0]
    dot_count = host_part.count(".")
    has_suspicious_tokens = any(
        tok in lower_url for tok in ("login", "verify", "secure", "account", "update", "auth", "signin", "bank", "free", "bonus")
    )
    has_symbols = any(sym in lower_url for sym in ("@", "-", "%", "=", "?", "&", "~"))
    is_long = len(url) >= 75
    is_short = len(url) <= 25

    if pred_label == 1 and true_label == 0:
        # Safe URL flagged as phishing: check if legitimate paths/tokens/symbols mimic phishing shapes.
        if has_suspicious_tokens:
            reasons.append("contains common account/security words (like login/account/secure/update) in a legitimate path or parameter")
        if is_long or dot_count >= 3:
            reasons.append(f"has extra length ({len(url)} chars) or multiple dots ({dot_count} in host) common in tracking or CDN URLs")
        if has_symbols:
            reasons.append("includes query/path symbols (@, -, %, =, ?) that phishing URLs often use")
        if not reasons:
            reasons.append("uses character n-grams or path structures that co-occurred with phishing examples during training")
    else:
        # Phishing URL missed as safe: check if it looks clean, short, or mimics familiar domains/words.
        if is_short and dot_count <= 2 and not has_symbols:
            reasons.append(f"looks short ({len(url)} chars) and clean with few dots ({dot_count}), resembling ordinary benign links")
        if not has_suspicious_tokens:
            reasons.append("avoids obvious bait words (login/verify/secure/account) and relies on disguised or newly registered domains")
        if not reasons:
            reasons.append("blends benign-looking characters or subtle typosquatting that stayed below the 0.50 probability threshold")

    return f"{error_type} | p_phishing={prob:.4f} | Likely confusion: " + "; ".join(reasons)


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    test_path = project_root / "data" / "test.csv"
    checkpoint_path = project_root / "models" / "cnn_char.pt"

    # Load held-out test URLs and labels without making any network requests.
    df_test = pd.read_csv(test_path, usecols=["url", "label"], dtype={"url": "string"})
    df_test = df_test.dropna(subset=["url", "label"]).copy()
    urls = df_test["url"].astype(str).reset_index(drop=True)
    y_true = df_test["label"].astype(int).reset_index(drop=True)

    device = torch.device("cpu")
    ckpt = torch.load(checkpoint_path, map_location=device)
    vocab = ckpt["vocab"]
    max_len = int(ckpt.get("max_len", 200))

    model = CharPhishingCNN(vocab_size=len(vocab)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    dataset = UrlCharDataset(urls, y_true, vocab, max_len=max_len)
    loader = torch.utils.data.DataLoader(dataset, batch_size=128, shuffle=False)

    probs_list: list[float] = []
    with torch.no_grad():
        for batch_x, _ in loader:
            batch_probs = model(batch_x).squeeze(1).cpu().numpy().tolist()
            probs_list.extend(float(p) for p in batch_probs)

    # Collect every test row where binary prediction (threshold 0.5) disagrees with true label.
    mistakes: list[dict] = []
    for idx, (url_val, actual_val, prob_val) in enumerate(zip(urls, y_true, probs_list)):
        pred_val = 1 if prob_val >= 0.5 else 0
        if pred_val != actual_val:
            mistakes.append(
                {
                    "index": idx,
                    "url": url_val,
                    "true_label": actual_val,
                    "pred_label": pred_val,
                    "prob": prob_val,
                }
            )

    print(f"Total test errors found: {len(mistakes)} out of {len(urls)} test URLs")
    print("Showing 10 misclassified test URLs:\n")

    # Sample evenly across errors so you see both false positives and false negatives if both exist.
    sample_count = min(10, len(mistakes))
    if sample_count > 0:
        step = len(mistakes) / sample_count
        chosen = [mistakes[int(i * step)] for i in range(sample_count)]
    else:
        chosen = []

    for rank, item in enumerate(chosen, start=1):
        diagnosis = diagnose_url(item["url"], item["true_label"], item["pred_label"], item["prob"])
        print(f"[{rank:02d}] test_row={item['index']} | actual={item['true_label']} | pred={item['pred_label']}")
        print(f"     URL : {item['url']}")
        print(f"     Note: {diagnosis}\n")


if __name__ == "__main__":
    main()