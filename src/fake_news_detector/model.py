"""Train, persist, and explain a transparent TF-IDF news classifier."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline


@dataclass
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    influential_terms: list[dict[str, float | str]]


class FakeNewsClassifier:
    """A small, explainable text-classification model suitable for a baseline."""

    def __init__(self) -> None:
        self.pipeline = Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        stop_words="english",
                        ngram_range=(1, 2),
                        min_df=1,
                        max_df=0.98,
                        max_features=12_000,
                        sublinear_tf=True,
                    ),
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=2_000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )

    def fit(self, texts: list[str], labels: list[str]) -> "FakeNewsClassifier":
        self.pipeline.fit(texts, labels)
        return self

    def predict(self, text: str) -> Prediction:
        if not text or not text.strip():
            raise ValueError("Please enter a headline or article body.")

        probabilities_array = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.named_steps["classifier"].classes_
        probabilities = {
            str(label): round(float(probability), 4)
            for label, probability in zip(classes, probabilities_array)
        }
        index = int(np.argmax(probabilities_array))
        label = str(classes[index])
        return Prediction(
            label=label,
            confidence=round(float(probabilities_array[index]), 4),
            probabilities=probabilities,
            influential_terms=self._explain(text, label),
        )

    def _explain(self, text: str, predicted_label: str) -> list[dict[str, float | str]]:
        """Show TF-IDF terms whose logistic-regression weights support the output."""
        vectorizer = self.pipeline.named_steps["tfidf"]
        classifier = self.pipeline.named_steps["classifier"]
        vector = vectorizer.transform([text])
        feature_names = vectorizer.get_feature_names_out()
        nonzero = vector.nonzero()[1]
        if not len(nonzero):
            return []

        # For binary sklearn logistic regression, coef_ describes classes_[1].
        classes = list(classifier.classes_)
        direction = 1 if predicted_label == classes[1] else -1
        contributions = vector.data * classifier.coef_[0, nonzero] * direction
        top_indexes = np.argsort(contributions)[::-1][:5]
        result: list[dict[str, float | str]] = []
        for idx in top_indexes:
            contribution = float(contributions[idx])
            if contribution > 0:
                result.append(
                    {"term": str(feature_names[nonzero[idx]]), "weight": round(contribution, 4)}
                )
        return result

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str | Path) -> "FakeNewsClassifier":
        return joblib.load(path)

    def model_card(self) -> dict[str, Any]:
        vectorizer = self.pipeline.named_steps["tfidf"]
        return {
            "algorithm": "TF-IDF + Logistic Regression",
            "features": int(len(vectorizer.vocabulary_)),
            "classes": [str(item) for item in self.pipeline.named_steps["classifier"].classes_],
        }
