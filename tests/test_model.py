from fake_news_detector.model import FakeNewsClassifier


def test_model_predicts_known_training_patterns() -> None:
    texts = [
        "official report describes audited employment data",
        "city council publishes budget and meeting minutes",
        "secret miracle cure doctors refuse to reveal",
        "government hides alien signal from every citizen",
    ]
    labels = ["real", "real", "fake", "fake"]
    model = FakeNewsClassifier().fit(texts, labels)
    result = model.predict("secret miracle cure is hidden by doctors")
    assert result.label == "fake"
    assert 0.5 <= result.confidence <= 1.0
