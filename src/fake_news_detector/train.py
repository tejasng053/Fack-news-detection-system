"""Command-line training workflow with evaluation and model metadata."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from .model import FakeNewsClassifier
from .preprocessing import combine_article


VALID_LABELS = {"fake", "real"}


def load_dataset(path: str | Path) -> tuple[list[str], list[str]]:
    data = pd.read_csv(path)
    required = {"label"}
    if not required.issubset(data.columns):
        raise ValueError("CSV must contain a 'label' column and a 'title' or 'text' column.")
    if not ({"title", "text"} & set(data.columns)):
        raise ValueError("CSV must contain at least one of: title, text.")

    data["label"] = data["label"].astype(str).str.strip().str.lower()
    data = data[data["label"].isin(VALID_LABELS)].copy()
    title = data["title"] if "title" in data.columns else pd.Series("", index=data.index)
    text = data["text"] if "text" in data.columns else pd.Series("", index=data.index)
    data["article"] = [combine_article(headline, body) for headline, body in zip(title, text)]
    data = data[data["article"].str.len() > 8]
    if data["label"].nunique() != 2 or data["label"].value_counts().min() < 3:
        raise ValueError("Training data needs at least three usable records for both fake and real labels.")
    return data["article"].tolist(), data["label"].tolist()


def train_and_evaluate(data_path: str | Path, output_dir: str | Path) -> dict:
    texts, labels = load_dataset(data_path)
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=0.25,
        stratify=labels,
        random_state=42,
    )
    model = FakeNewsClassifier().fit(train_texts, train_labels)
    predictions = [model.predict(text).label for text in test_texts]

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "fake_news_model.joblib"
    model.save(model_path)
    metrics = {
        "trained_at_utc": datetime.now(UTC).isoformat(),
        "dataset": str(data_path),
        "records": len(texts),
        "train_records": len(train_texts),
        "test_records": len(test_texts),
        "accuracy": round(float(accuracy_score(test_labels, predictions)), 4),
        "macro_f1": round(float(f1_score(test_labels, predictions, average="macro")), 4),
        "confusion_matrix": confusion_matrix(test_labels, predictions, labels=["fake", "real"]).tolist(),
        "classification_report": classification_report(
            test_labels, predictions, labels=["fake", "real"], output_dict=True, zero_division=0
        ),
        "model": model.model_card(),
        "important_note": "Metrics from demo_news.csv are illustrative only; use a vetted, held-out dataset for real claims.",
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Fake News Detection System.")
    parser.add_argument("--data", default="data/demo_news.csv", help="CSV containing title, text (optional), and label")
    parser.add_argument("--output-dir", default="artifacts", help="Directory for model and metrics files")
    args = parser.parse_args()
    metrics = train_and_evaluate(args.data, args.output_dir)
    print(f"Model saved to {Path(args.output_dir) / 'fake_news_model.joblib'}")
    print(f"Accuracy: {metrics['accuracy']:.2%} | Macro F1: {metrics['macro_f1']:.2%}")


if __name__ == "__main__":
    main()
