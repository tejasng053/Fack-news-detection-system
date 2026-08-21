"""Text validation and normalisation used by both training and inference."""

from __future__ import annotations

import re
from html import unescape


def clean_text(text: object) -> str:
    """Return readable, whitespace-normalised text without destroying meaning."""
    if text is None:
        return ""
    value = unescape(str(text)).lower()
    value = re.sub(r"https?://\S+|www\.\S+", " ", value)
    value = re.sub(r"[^a-z0-9'\s]", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def combine_article(title: object = "", text: object = "") -> str:
    """Combine headline and body so the headline has useful influence."""
    cleaned_title = clean_text(title)
    cleaned_text = clean_text(text)
    if cleaned_title and cleaned_text:
        # Headline twice: it is concise and highly informative, without changing labels.
        return f"{cleaned_title} {cleaned_title} {cleaned_text}"
    return cleaned_title or cleaned_text
