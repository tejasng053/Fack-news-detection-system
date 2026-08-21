"""Streamlit dashboard for interactive fake-news classification."""

from pathlib import Path
import sys

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from fake_news_detector.model import FakeNewsClassifier  # noqa: E402
from fake_news_detector.preprocessing import combine_article  # noqa: E402

MODEL_PATH = ROOT / "artifacts" / "fake_news_model.joblib"


@st.cache_resource
def get_model() -> FakeNewsClassifier:
    return FakeNewsClassifier.load(MODEL_PATH)


st.set_page_config(page_title="Fake News Detector", page_icon="📰", layout="centered")
st.title("Fake News Detection System")
st.caption("An explainable NLP baseline using TF-IDF and Logistic Regression")

if not MODEL_PATH.exists():
    st.error("No trained model found. Run `make train` in the project folder, then refresh this page.")
    st.stop()

with st.form("news-form"):
    title = st.text_input("Headline", placeholder="Enter a news headline")
    body = st.text_area("Article text (optional)", height=180, placeholder="Paste the article body here...")
    submitted = st.form_submit_button("Analyze article", type="primary")

if submitted:
    article = combine_article(title, body)
    if len(article) < 12:
        st.warning("Please enter a more detailed headline or article body.")
    else:
        result = get_model().predict(article)
        display_label = "Likely Fake" if result.label == "fake" else "Likely Real"
        st.subheader(display_label)
        st.metric("Model confidence", f"{result.confidence:.0%}")
        left, right = st.columns(2)
        left.metric("Fake probability", f"{result.probabilities.get('fake', 0):.0%}")
        right.metric("Real probability", f"{result.probabilities.get('real', 0):.0%}")

        if result.influential_terms:
            st.markdown("#### Terms that influenced this result")
            st.write(", ".join(f"`{item['term']}`" for item in result.influential_terms)
            )

st.divider()
st.info(
    "Responsible use: this is a screening aid, not a fact-checker. Verify claims with reliable sources, "
    "check publication dates, and consider the broader context before sharing or acting on a story."
)
