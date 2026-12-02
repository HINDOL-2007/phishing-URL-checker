from pathlib import Path
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.pipeline import Pipeline

# Reuse the same seed so model initialization and tuning stay repeatable.
RANDOM_SEED = 42


def load_split(csv_path: Path) -> tuple[pd.Series, pd.Series]:
    """Load URL text and integer labels (0 = safe, 1 = phishing) from a split CSV."""
    df = pd.read_csv(csv_path, usecols=["url", "label"], dtype={"url": "string"})
    df = df.dropna(subset=["url", "label"]).copy()
    urls = df["url"].astype(str)
    labels = df["label"].astype(int)
    return urls, labels


def evaluate_predictions(name: str, y_true: pd.Series, y_pred) -> None:
    """Print accuracy, precision, recall, and a labeled 2x2 confusion matrix."""
    acc = accuracy_score(y_true, y_pred) * 100.0
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0) * 100.0
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0) * 100.0

    # In scikit-learn confusion_matrix(y_true, y_pred, labels=[0, 1]):
    # row 0 = actual safe (0), row 1 = actual phishing (1)
    # col 0 = predicted safe (0), col 1 = predicted phishing (1)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    print(f"\n=== {name} ===")
    print(f"Accuracy : {acc:.2f}%")
    print(f"Precision: {prec:.2f}% (of predicted phishing, how many are truly phishing)")
    print(f"Recall   : {rec:.2f}% (of true phishing, how many were caught)")
    print("2x2 Confusion Matrix (rows = actual, cols = predicted):")
    print("               Pred Safe (0)   Pred Phishing (1)")
    print(f"Actual Safe (0)     TN = {tn:5d}        FP = {fp:5d}")
    print(f"Actual Phish(1)     FN = {fn:5d}        TP = {tp:5d}")


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_dir = project_root / "data"
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    # Load only train and validation first; keep test.csv untouched until final evaluation.
    x_train, y_train = load_split(data_dir / "train.csv")
    x_val, y_val = load_split(data_dir / "val.csv")

    # Tune regularization strength C on validation data only.
    # Larger C means weaker regularization (allows larger weights on character n-grams);
    # smaller C means stronger regularization (shrinks weights to reduce overfitting).
    candidate_c_values = [0.5, 1.0, 2.0, 5.0]
    best_c = candidate_c_values[0]
    best_val_acc = -1.0

    for c_val in candidate_c_values:
        # analyzer="char" inspects character sequences directly instead of splitting on spaces,
        # which helps catch suspicious substrings like "@", "//", or phishing brand/path pieces.
        # lowercase=False preserves URLs as already cleaned in Stage 1 without re-normalizing.
        pipe = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        analyzer="char",
                        ngram_range=(2, 4),
                        lowercase=False,
                        min_df=2,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=c_val,
                        max_iter=1000,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        )

        # Fit strictly on training data so validation never leaks into learned parameters.
        pipe.fit(x_train, y_train)

        # Check validation accuracy to pick the best hyperparameter C.
        val_pred = pipe.predict(x_val)
        val_acc = accuracy_score(y_val, val_pred)
        print(f"Validation check -> C={c_val:<4} | val accuracy={val_acc * 100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_c = c_val

    print(f"\nSelected best C from validation set: {best_c} (val accuracy: {best_val_acc * 100:.2f}%)")

    # Refit on train + val using the validation-selected C so we use all non-test data
    # after tuning is complete, while keeping test.csv completely unseen.
    x_train_val = pd.concat([x_train, x_val], ignore_index=True)
    y_train_val = pd.concat([y_train, y_val], ignore_index=True)

    final_model = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    analyzer="char",
                    ngram_range=(2, 4),
                    lowercase=False,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=best_c,
                    max_iter=1000,
                    random_state=RANDOM_SEED,
                ),
            ),
        ]
    )
    final_model.fit(x_train_val, y_train_val)

    # Evaluate once on test.csv after all training and tuning decisions are finished.
    x_test, y_test = load_split(data_dir / "test.csv")
    test_pred = final_model.predict(x_test)
    evaluate_predictions("Test Set Evaluation (Baseline TF-IDF + LogisticRegression)", y_test, test_pred)

    # Save the fitted pipeline (vectorizer + classifier together) so later stages can reuse it.
    model_path = models_dir / "baseline_logreg.joblib"
    joblib.dump(final_model, model_path)
    print(f"\nSaved baseline model to {model_path}")


if __name__ == "__main__":
    main()