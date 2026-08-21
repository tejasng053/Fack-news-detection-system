# Fake News Detection System

An end-to-end, explainable NLP application that classifies a news headline or article as **likely fake** or **likely real**. It is designed as a strong portfolio project for a Python/ML interview: the model is reusable, evaluated on a held-out split, exposed through a UI and local HTTP API, and includes explanation terms for each result.

> Important: this project is a machine-learning screening tool, not a fact-checking authority. It should never be used as the sole basis for sharing, moderation, medical, financial, legal, or civic decisions.

## Features

- Text preparation: URL removal, lowercase conversion, punctuation cleanup, whitespace normalization, and headline/body combination.
- Explainable NLP model: TF-IDF unigram and bigram features with class-balanced Logistic Regression.
- Evaluation: stratified train/test split, accuracy, macro F1, confusion matrix, and a per-class report in `artifacts/metrics.json`.
- Interactive UI: Streamlit dashboard with predicted class, confidence, probabilities, and influential terms.
- Local API: zero-dependency HTTP server with `GET /health` and `POST /predict`.
- Quality checks: unit tests for preprocessing and model behavior.

## Architecture

```text
Headline + article body
        |
Text normalization
        |
TF-IDF vectorizer (unigrams + bigrams)
        |
Logistic Regression classifier
        |------------------------------|
Prediction + confidence       Influential terms
        |                              |
Streamlit UI / HTTP API       Responsible-use notice
```

## Quick start

Run these commands inside this project directory.

```bash
python3 -m pip install -r requirements.txt
make train
make test
make app
```

Open the local URL Streamlit prints, usually `http://localhost:8501`.

### API

```bash
make api
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{"title":"Secret herb cures every disease", "text":"Anonymous insiders say doctors hide it."}'
```

Example response fields: `label`, `confidence`, `probabilities`, and `influential_terms`.

## Training with a real dataset

The included `data/demo_news.csv` is synthetic and intentionally small. It proves the full workflow works but **must not** be used to claim real-world model accuracy. For a serious portfolio demo, replace it with a vetted dataset using this schema:

```csv
title,text,label
"Headline","Full article text",fake
"Headline","Full article text",real
```

Then train again:

```bash
PYTHONPATH=src python3 -m fake_news_detector.train --data path/to/your_news.csv
```

Good practices for a larger dataset:

- deduplicate syndicated articles and remove leakage between train and test splits;
- maintain label balance or keep `class_weight="balanced"`;
- preserve a final unseen test set;
- report precision, recall, macro F1, and the confusion matrix - not accuracy alone;
- inspect errors by source, topic, date, language, and writing style for bias;
- record dataset license, sources, collection date, and annotation policy.

## Project structure

```text
app.py                              Streamlit interface
api.py                              Local JSON API
src/fake_news_detector/
  preprocessing.py                  Shared text cleaning
  model.py                          Model and explanation logic
  train.py                          Training and evaluation workflow
data/demo_news.csv                  Synthetic demo data
artifacts/                          Generated model and metrics
tests/                              Unit tests
docs/INTERVIEW_NOTES.md             Interview talking points
```

## Design decisions

| Choice | Reason |
|---|---|
| TF-IDF | A strong, fast sparse-text baseline that is easy to inspect. |
| Bigrams | Captures short phrases such as `secret cure`, not only individual words. |
| Logistic Regression | Gives calibrated-style class probabilities and per-feature coefficients. |
| `class_weight="balanced"` | Reduces the effect of unequal class counts. |
| Macro F1 | Treats fake and real classes equally, even when class balance changes. |
| Explanation terms | Lets a user see words or phrases that contributed to the result. |

## Limitations and future work

- The system learns writing patterns, not truth itself. A polished false story can be misclassified, and a legitimate unusual story can be flagged.
- It does not verify claims against primary sources, publication history, images, or knowledge graphs.
- Confidence reflects model certainty on its learned patterns, not factual certainty.
- Future improvements: source credibility features, claim retrieval, transformer embeddings, multilingual support, calibration checks, bias audits, and model monitoring.

See `docs/INTERVIEW_NOTES.md` for a concise interview narrative and likely questions.
