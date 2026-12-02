from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Fixed seed makes the random shuffle repeatable so experiments are fair.
RANDOM_SEED = 42


def clean_url_text(raw_url: str) -> str:
    """Normalize a URL string as plain text without making network requests."""
    # Strip outer spaces and lowercase so 'HTTP://Example.COM' and 'http://example.com' match.
    text = str(raw_url).strip().lower()

    # Remove leading scheme prefixes so the model focuses on host, path, and query patterns
    # instead of splitting on a nearly constant 'http://' vs 'https://' prefix.
    if text.startswith("https://"):
        text = text[len("https://") :]
    elif text.startswith("http://"):
        text = text[len("http://") :]

    return text.strip()


def print_split_summary(name: str, df: pd.DataFrame) -> None:
    """Print row count and class balance (0 = safe, 1 = phishing) for a dataset split."""
    total = len(df)
    safe_count = int((df["label"] == 0).sum())
    phishing_count = int((df["label"] == 1).sum())
    safe_pct = (safe_count / total) * 100 if total else 0.0
    phishing_pct = (phishing_count / total) * 100 if total else 0.0
    print(
        f"{name:5s} -> rows: {total:6d} | "
        f"safe (0): {safe_count:5d} ({safe_pct:.2f}%) | "
        f"phishing (1): {phishing_count:5d} ({phishing_pct:.2f}%)"
    )


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    input_path = data_dir / "urls.csv"

    # Load only the two needed columns as strings so URLs stay plain text.
    df = pd.read_csv(input_path, usecols=["url", "label"], dtype={"url": "string", "label": "string"})

    # Drop rows with missing values so string cleaning and label mapping never fail.
    df = df.dropna(subset=["url", "label"]).copy()

    # Normalize label strings before mapping to integers.
    normalized_label = df["label"].str.strip().str.lower()
    label_map = {"safe": 0, "phishing": 1}
    df["label"] = normalized_label.map(label_map)

    # Drop any row whose label is neither 'safe' nor 'phishing'.
    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(int)

    # Clean URL text (lowercase and strip http:// or https://) without fetching anything.
    df["url"] = df["url"].map(clean_url_text)
    df = df[df["url"].str.len() > 0].copy()

    # Deduplicate by URL before splitting to prevent the same URL from appearing in
    # both training and evaluation splits (which would leak answers and inflate scores).
    df = df.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)

    # First split off 80% train and 20% temp (which will become 10% val + 10% test).
    # Stratifying preserves the safe-to-phishing ratio across every split.
    train_df, temp_df = train_test_split(
        df,
        test_size=0.20,
        stratify=df["label"],
        random_state=RANDOM_SEED,
    )

    # Split the 20% temp set evenly into 10% validation and 10% test.
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["label"],
        random_state=RANDOM_SEED,
    )

    train_path = data_dir / "train.csv"
    val_path = data_dir / "val.csv"
    test_path = data_dir / "test.csv"

    # Save without pandas row indices so CSV files stay clean with columns: url,label.
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    print("Saved splits to data/train.csv, data/val.csv, and data/test.csv")
    print_split_summary("train", train_df)
    print_split_summary("val", val_df)
    print_split_summary("test", test_df)


if __name__ == "__main__":
    main()