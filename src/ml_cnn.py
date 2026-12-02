import random
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# Fixed seed keeps weight initialization, shuffling, and sampling consistent across runs.
RANDOM_SEED = 42

# Cap URL character length at 200 so every tensor in a batch has identical width
# without needing slow dynamic padding per batch on CPU.
MAX_URL_LEN = 200

# Reserve ID 0 for padding (short URLs) and ID 1 for unknown characters (rare symbols).
PAD_ID = 0
UNK_ID = 1


def set_seed(seed: int = RANDOM_SEED) -> None:
    """Seed Python, NumPy, and PyTorch RNGs for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_char_vocab(urls: pd.Series) -> dict[str, int]:
    """Build character-to-integer ID mapping strictly from training URLs."""
    # Building vocabulary only on training data avoids peeking at val/test characters.
    vocab: dict[str, int] = {"<PAD>": PAD_ID, "<UNK>": UNK_ID}
    unique_chars = sorted({ch for url in urls for ch in str(url)})
    for ch in unique_chars:
        if ch not in vocab:
            vocab[ch] = len(vocab)
    return vocab


def encode_url(url: str, vocab: dict[str, int], max_len: int = MAX_URL_LEN) -> list[int]:
    """Convert a cleaned URL string into a fixed-length list of integer IDs."""
    # Truncate long URLs at max_len and pad shorter ones with PAD_ID (0) on the right.
    ids = [vocab.get(ch, UNK_ID) for ch in str(url)[:max_len]]
    if len(ids) < max_len:
        ids.extend([PAD_ID] * (max_len - len(ids)))
    return ids


class UrlCharDataset(Dataset):
    """PyTorch Dataset wrapping encoded URL ID arrays and binary labels (0/1)."""

    def __init__(self, urls: pd.Series, labels: pd.Series, vocab: dict[str, int], max_len: int = MAX_URL_LEN):
        encoded = [encode_url(u, vocab, max_len) for u in urls]
        # int64 (torch.long) is required by nn.Embedding index lookups.
        self.x = torch.tensor(encoded, dtype=torch.long)
        # float32 shape (N, 1) matches BCEWithLogitsLoss target shape.
        self.y = torch.tensor(labels.to_numpy(dtype=np.float32), dtype=torch.float32).unsqueeze(1)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.x[idx], self.y[idx]


class CharPhishingCNN(nn.Module):
    """1D character CNN with embedding, conv layers, global max pooling, and sigmoid output."""

    def __init__(self, vocab_size: int, embed_dim: int = 32, num_filters: int = 64, dropout: float = 0.3):
        super().__init__()
        # Embedding maps each integer character ID to a dense vector of size embed_dim.
        # padding_idx=PAD_ID keeps the padding vector zeroed instead of learning noise from pads.
        self.embedding = nn.Embedding(num_embeddings=vocab_size, embedding_dim=embed_dim, padding_idx=PAD_ID)

        # nn.Conv1d expects input shape (batch_size, channels_in, seq_len).
        # After embedding, shape is (batch_size, seq_len, embed_dim), so we transpose(1, 2).
        self.conv3 = nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(in_channels=embed_dim, out_channels=num_filters, kernel_size=5, padding=2)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

        # Concatenating global max pool outputs from kernel sizes 3 and 5 gives num_filters * 2 features.
        self.fc = nn.Linear(num_filters * 2, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L) -> emb: (B, L, E) -> feat_in: (B, E, L)
        emb = self.embedding(x)
        feat_in = emb.transpose(1, 2)

        # Apply ReLU after each 1D convolution to model non-linear character combinations.
        h3 = self.relu(self.conv3(feat_in))
        h5 = self.relu(self.conv5(feat_in))

        # Global max pooling takes the strongest activation across all 200 positions per filter.
        # This lets a suspicious pattern (like "@login" or a weird path) trigger regardless of position.
        p3 = torch.amax(h3, dim=2)
        p5 = torch.amax(h5, dim=2)

        pooled = torch.cat([p3, p5], dim=1)
        dropped = self.dropout(pooled)
        logits = self.fc(dropped)
        probs = self.sigmoid(logits)
        return probs


def load_split(csv_path: Path, max_rows: int | None = None, seed: int = RANDOM_SEED) -> tuple[pd.Series, pd.Series]:
    """Load URLs and labels from CSV, optionally taking a reproducible subset for smoke testing."""
    df = pd.read_csv(csv_path, usecols=["url", "label"], dtype={"url": "string"})
    df = df.dropna(subset=["url", "label"]).copy()
    if max_rows is not None and len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=seed).reset_index(drop=True)
    return df["url"].astype(str), df["label"].astype(int)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one pass over a DataLoader; updates weights only when optimizer is provided."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    all_preds: list[int] = []
    all_targets: list[int] = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch_x, batch_y in loader:
            if is_train:
                optimizer.zero_grad()

            probs = model(batch_x)
            # Clamp slightly away from 0 and 1 before BCELoss to avoid log(0) numerical instability.
            safe_probs = torch.clamp(probs, min=1e-7, max=1.0 - 1e-7)
            loss = criterion(safe_probs, batch_y)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += float(loss.item()) * len(batch_y)
            preds = (probs.squeeze(1) >= 0.5).to(torch.int64).cpu().numpy()
            targets = batch_y.squeeze(1).to(torch.int64).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_targets.extend(targets.tolist())

    avg_loss = total_loss / max(len(all_targets), 1)
    acc = accuracy_score(all_targets, all_preds)
    return avg_loss, acc


def evaluate_test_once(model: nn.Module, test_loader: DataLoader) -> None:
    """Evaluate once on held-out test data and print metrics + 2x2 confusion matrix."""
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            probs = model(batch_x).squeeze(1)
            preds = (probs >= 0.5).to(torch.int64).cpu().numpy()
            targets = batch_y.squeeze(1).to(torch.int64).cpu().numpy()
            y_pred.extend(preds.tolist())
            y_true.extend(targets.tolist())

    acc = accuracy_score(y_true, y_pred) * 100.0
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0) * 100.0
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0) * 100.0
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    print("\n=== Final Test Evaluation (Character CNN) ===")
    print(f"Accuracy : {acc:.2f}%")
    print(f"Precision: {prec:.2f}%")
    print(f"Recall   : {rec:.2f}%")
    print("2x2 Confusion Matrix (rows = actual, cols = predicted):")
    print("               Pred Safe (0)   Pred Phishing (1)")
    print(f"Actual Safe (0)     TN = {tn:5d}        FP = {fp:5d}")
    print(f"Actual Phish(1)     FN = {fn:5d}        TP = {tp:5d}")


def train_and_eval(
    mode_name: str,
    epochs: int,
    batch_size: int,
    lr: float,
    max_train_rows: int | None,
    max_val_rows: int | None,
    save_path: Path | None,
) -> None:
    """Train CNN on train split, check val split each epoch, and evaluate test split once."""
    set_seed(RANDOM_SEED)
    device = torch.device("cpu")

    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"

    x_train, y_train = load_split(data_dir / "train.csv", max_rows=max_train_rows, seed=RANDOM_SEED)
    x_val, y_val = load_split(data_dir / "val.csv", max_rows=max_val_rows, seed=RANDOM_SEED)
    x_test, y_test = load_split(data_dir / "test.csv", max_rows=None, seed=RANDOM_SEED)

    vocab = build_char_vocab(x_train)
    train_ds = UrlCharDataset(x_train, y_train, vocab, MAX_URL_LEN)
    val_ds = UrlCharDataset(x_val, y_val, vocab, MAX_URL_LEN)
    test_ds = UrlCharDataset(x_test, y_test, vocab, MAX_URL_LEN)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = CharPhishingCNN(vocab_size=len(vocab)).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_acc = -1.0
    best_state = None

    print(f"\n--- {mode_name} (device={device}, vocab_size={len(vocab)}, epochs={epochs}) ---")
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer=optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, optimizer=None)
        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc * 100:.2f}% | "
            f"val_loss={val_loss:.4f} val_acc={val_acc * 100:.2f}%"
        )

        # Track best validation checkpoint so we keep the strongest generalizing weights.
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    evaluate_test_once(model, test_loader)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        # Save both model weights and character vocabulary so inference uses exact IDs.
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "vocab": vocab,
                "max_len": MAX_URL_LEN,
            },
            save_path,
        )
        print(f"Saved CNN checkpoint to {save_path}")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    checkpoint_path = project_root / "models" / "cnn_char.pt"

    # Step A: Tiny test run (5,000 URLs, 1 epoch) to verify shapes, gradients, and pipeline fast.
    train_and_eval(
        mode_name="Tiny Smoke Test (5,000 train URLs, 1 epoch)",
        epochs=1,
        batch_size=64,
        lr=1e-3,
        max_train_rows=5000,
        max_val_rows=1000,
        save_path=None,
    )

    # Step B: Full training run across all training URLs for 5 epochs on CPU.
    train_and_eval(
        mode_name="Full CPU Training (all train URLs, 5 epochs)",
        epochs=5,
        batch_size=128,
        lr=1e-3,
        max_train_rows=None,
        max_val_rows=None,
        save_path=checkpoint_path,
    )


if __name__ == "__main__":
    main()