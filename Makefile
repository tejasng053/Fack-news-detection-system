.PHONY: install train app api test

install:
	python3 -m pip install -r requirements.txt

train:
	PYTHONPATH=src python3 -m fake_news_detector.train --data data/demo_news.csv

app:
	PYTHONPATH=src streamlit run app.py

api:
	PYTHONPATH=src python3 api.py

test:
	PYTHONPATH=src pytest -q
