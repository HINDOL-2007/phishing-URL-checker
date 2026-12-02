import argparse
from pathlib import Path
import torch

from ml_cnn import CharPhishingCNN, PAD_ID, UNK_ID


def clean_url_for_inference(raw_url: str) -> str:
    """Apply the exact same text normalization used in Stage 1 without opening URLs."""
    # Match Stage 1 clean_url_text() line-for-line so training and inference see identical strings.
    text = str(raw_url).strip().lower()
    if text.startswith("https://"):
        text = text[len("https://") :]
    elif text.startswith("http://"):
        text = text[len("http://") :]
    return text.strip()


def encode_for_inference(cleaned_url: str, vocab: dict[str, int], max_len: int) -> torch.Tensor:
    """Map a cleaned URL string to a (1, max_len) int64 tensor using the saved vocabulary."""
    ids = [vocab.get(ch, UNK_ID) for ch in cleaned_url[:max_len]]
    if len(ids) < max_len:
        ids.extend([PAD_ID] * (max_len - len(ids)))
    # Unsqueeze dimension 0 so batch_size = 1 matches Conv1d input expectations.
    return torch.tensor(ids, dtype=torch.long).unsqueeze(0)


def load_cnn_model(checkpoint_path: Path | None = None, device: torch.device | None = None):
    """Load the saved PyTorch character CNN checkpoint, vocabulary, and max sequence length."""
    if checkpoint_path is None:
        project_root = Path(__file__).resolve().parent.parent
        checkpoint_path = project_root / "models" / "cnn_char.pt"
    if device is None:
        device = torch.device("cpu")

    ckpt = torch.load(checkpoint_path, map_location=device)
    vocab = ckpt["vocab"]
    max_len = int(ckpt.get("max_len", 200))

    model = CharPhishingCNN(vocab_size=len(vocab)).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    # Switch to eval mode so Dropout is disabled during prediction.
    model.eval()
    return model, vocab, max_len, device


def predict_url(url: str, model_bundle=None, threshold: float = 0.5) -> dict[str, object]:
    """Predict whether a URL string is 'phishing' or 'safe' along with its probability."""
    # Treat input strictly as text; never open, resolve, or request the URL.
    if model_bundle is None:
        model_bundle = load_cnn_model()
    model, vocab, max_len, device = model_bundle

    cleaned_url = clean_url_for_inference(url)
    x_tensor = encode_for_inference(cleaned_url, vocab, max_len).to(device)

    with torch.no_grad():
        # Model outputs phishing probability in [0.0, 1.0].
        phishing_prob = float(model(x_tensor).squeeze().item())

    is_phishing = phishing_prob >= threshold
    label = "phishing" if is_phishing else "safe"
    confidence = phishing_prob if is_phishing else (1.0 - phishing_prob)

    return {
        "input_url": str(url),
        "cleaned_url": cleaned_url,
        "label": label,
        "probability": round(phishing_prob, 6),
        "confidence": round(confidence, 6),
    }


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for single or multiple URLs."""
    parser = argparse.ArgumentParser(
        description="Predict whether URLs are phishing or safe using the trained character CNN (text only)."
    )
    parser.add_argument(
        "urls",
        nargs="+",
        help="One or more URL strings to classify without making network requests.",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Probability threshold for classifying as phishing (default: 0.5).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bundle = load_cnn_model()

    for raw_url in args.urls:
        result = predict_url(raw_url, model_bundle=bundle, threshold=args.threshold)
        print(
            f"URL: {result['input_url']} | "
            f"Cleaned: {result['cleaned_url']} | "
            f"Label: {result['label']} | "
            f"Phishing Prob: {result['probability']:.4f}"
        )


if __name__ == "__main__":
    main()