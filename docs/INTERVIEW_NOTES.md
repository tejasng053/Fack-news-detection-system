# Interview Notes: Fake News Detection System

## 60-second explanation

I built an end-to-end Fake News Detection System using Python, scikit-learn, and NLP. A user provides a headline and optional article body. The pipeline cleans the text, converts it into TF-IDF unigram and bigram features, and uses a class-balanced Logistic Regression model to predict whether the writing is likely fake or real. I exposed the trained model through a Streamlit dashboard and a local JSON API. Instead of returning only a label, the project shows confidence, probabilities for both classes, and the terms that most influenced the result. I also added a repeatable training command, held-out evaluation metrics, and unit tests. I describe it as a screening model rather than a fact-checker because language patterns are not proof of truth.

## Architecture walkthrough

1. **Input** - headline and article body enter from Streamlit or `POST /predict`.
2. **Preprocessing** - URLs, punctuation noise, and extra spaces are removed; headline text is repeated once when a body exists because it is concise and usually informative.
3. **Feature extraction** - TF-IDF measures how informative a word or phrase is in an article relative to the corpus. Bigrams preserve short phrases such as `secret cure`.
4. **Classification** - Logistic Regression combines weighted sparse features and produces probabilities for `fake` and `real`.
5. **Explanation** - the app multiplies active TF-IDF values by the corresponding model coefficients and displays the strongest supporting terms.
6. **Evaluation** - a stratified split keeps both labels represented in train and test data; the script stores accuracy, macro F1, a confusion matrix, and a detailed class report.

## Why this model?

- I chose TF-IDF plus Logistic Regression as an explainable and fast baseline. It trains quickly, works well with high-dimensional sparse text, and gives coefficients I can inspect.
- I considered Naive Bayes because it is fast, but Logistic Regression gives stronger probability behavior and clearer feature-weight explanations for this use case.
- A transformer model could capture deeper context, but it would require more compute, carefully curated data, monitoring, and more complex explainability. I would establish this baseline first and compare models fairly on the same held-out test set.

## How I measured it

I used a stratified 75/25 train-test split so both classes are represented in the holdout set. I report accuracy for an intuitive overview and macro F1 because it gives equal importance to both fake and real classes. I also examine the confusion matrix: false positives can wrongly flag legitimate reporting, while false negatives can miss misleading content. The included demo data is synthetic, so its metrics are workflow checks only. For a real claim, I would train on a licensed, vetted dataset and preserve an untouched test set.

## Responsible-AI answer

This model does not determine factual truth. It predicts from language patterns learned in its training data and can inherit bias from publishers, topics, writing styles, and labels. I added an explicit responsible-use notice, show explanations, avoid automated enforcement claims, and recommend verification with reliable primary sources. Before deployment, I would conduct source/topic bias tests, calibration analysis, privacy review, human-in-the-loop escalation, and drift monitoring.

## Questions you may be asked

### What is TF-IDF?

TF is term frequency: how much a token appears in a document. IDF reduces the weight of common words that appear across many documents. Their product emphasizes terms that are distinctive for an article. I used one- and two-word tokens to capture both vocabulary and short phrases.

### Why did you use macro F1 instead of accuracy alone?

Accuracy can look good if one class is much more common. Macro F1 averages F1 for each class equally, so it exposes whether the model is weak on either fake or real news.

### What is data leakage in this project?

Leakage happens if information from the test set influences training. For news data, near-duplicate syndicated articles, the same event appearing in both splits, publisher names, or future metadata can make metrics unrealistically high. I would group and deduplicate records before splitting.

### How does the explanation work?

For the input's nonzero TF-IDF features, I multiply each feature value by its Logistic Regression coefficient. Terms with the largest positive contribution toward the predicted class are shown. This is local model evidence, not a causal explanation or fact verification.

### What would you improve next?

I would add a larger licensed dataset, compare a linear SVM and transformer baseline, use time-based splits, retrieve supporting and contradicting evidence from trusted sources, add multilingual evaluation, calibrate probabilities, and monitor performance after deployment.

### What challenge did you face?

The central challenge is that fake-news detection is not simply a text-classification problem: truth may depend on time, sources, and context not present in the text. I addressed that by making the baseline explainable, reporting limitations, and positioning it as a support tool rather than an automatic decision-maker.
