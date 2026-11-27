# Fake News Text Pattern Detector

A beginner NLP + Machine Learning project using TF-IDF and Logistic Regression with a Streamlit interface.

## Features
- Accepts a headline or short news text
- Cleans and vectorizes text using TF-IDF
- Predicts between two demo labels: `Likely Reliable` and `Suspicious Pattern`
- Shows model confidence and test accuracy
- Simple interactive web app

## Run locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Files
- `app.py` — Streamlit user interface
- `model.py` — sample data, text cleaning and ML training
- `requirements.txt` — Python dependencies

## Workflow
1. Prepare small illustrative text examples.
2. Clean text by lowercasing and removing punctuation.
3. Convert text into TF-IDF numerical features.
4. Train a Logistic Regression classifier.
5. Evaluate on a held-out test split.
6. Predict the category for user-entered text.

## Important limitations
This project uses only a tiny, hand-written illustrative dataset. The labels are not independently fact-checked and the model does not determine truth. It may misclassify real news, satire, opinions, or unfamiliar topics. Do not use it to make real-world credibility decisions. Replace the demo dataset with a large, balanced, verified dataset and conduct proper evaluation before any research use.
