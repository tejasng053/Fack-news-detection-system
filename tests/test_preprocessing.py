from fake_news_detector.preprocessing import clean_text, combine_article


def test_clean_text_normalises_urls_case_and_space() -> None:
    assert clean_text("HELLO! Visit https://example.com  now.") == "hello visit now"


def test_combine_article_repeats_title_when_body_exists() -> None:
    assert combine_article("Market Update", "Prices changed today") == (
        "market update market update prices changed today"
    )
