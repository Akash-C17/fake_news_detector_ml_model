# Fake News Detector — NLP & Machine Learning Classifier

[![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)

An end-to-end NLP classification pipeline and interactive **Streamlit** web application that classifies news articles as **Fake** or **Real** with prediction confidence scores.

---

## Overview & Pipeline

1. **Data Preparation (`train_model.py`)** — Loads labeled `Fake.csv` and `True.csv` datasets (Kaggle Fake and Real News Dataset) with an 80/20 train-test split.
2. **Text Vectorization** — Applies `TfidfVectorizer(stop_words="english", max_df=0.7)` to extract informative n-gram/term weights.
3. **Model Training & Persistence** — Trains a **Logistic Regression** classifier, reports test accuracy, and serializes `model.pkl` and `vectorizer.pkl`.
4. **Inference (`predict.py` & `app.py`)** — Supports both CLI inference and a Streamlit UI displaying the predicted label alongside `predict_proba` confidence.

---

## Project Structure

```text
fake_news_detector_ml_model/
├── dataset/            # Fake.csv and True.csv datasets
├── train_model.py      # TF-IDF feature extraction & Logistic Regression training
├── predict.py          # Scripted prediction helper
├── app.py              # Streamlit web interface
└── requirements.txt    # Python dependencies
```

---

## Setup & Usage

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train and save the model artifacts (model.pkl, vectorizer.pkl)
python train_model.py

# 3. Launch the Streamlit web app
streamlit run app.py
```
